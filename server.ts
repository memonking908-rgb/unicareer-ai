import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, ThinkingLevel, type GenerateContentResponse } from '@google/genai';
import {
  buildSystemInstruction,
  CAREER_COMPARISON_SCHEMA,
  CAREER_DISCOVERY_SCHEMA,
  CV_REVIEW_SCHEMA,
  INTERVIEW_EVAL_SCHEMA,
  INTERVIEW_QUESTIONS_SCHEMA,
  PROFILE_EXTRACTION_SCHEMA,
  ROADMAP_SCHEMA,
  SKILL_GAP_SCHEMA,
} from './server/prompts.ts';
import type {
  CounsellingModeId,
  GroundingSource,
  StudentProfile,
} from './src/types/career.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const MODEL_NAME = 'gemini-4-hydrogen';

const VALID_MODES = new Set<CounsellingModeId>([
  'career_discovery',
  'career_comparison',
  'skill_gap',
  'career_roadmap',
  'internship_guidance',
  'cv_assistant',
  'interview_coach',
  'course_finder',
  'freelancing_guide',
  'market_research',
]);

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new ApiError(500, 'GEMINI_API_KEY is not configured in Settings > Secrets.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

function sanitizeString(value: unknown, maxLen = 2000): string {
  if (typeof value !== 'string') return '';
  return value.trim().slice(0, maxLen);
}

function sanitizeProfile(raw: unknown): StudentProfile {
  const obj = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const lang = obj.preferredLanguage;
  const preferredLanguage =
    lang === 'Urdu' || lang === 'Roman Urdu' || lang === 'English' ? lang : 'English';
  const budget = obj.budgetLevel;
  const budgetLevel =
    budget === 'Free resources only' || budget === 'Low budget' || budget === 'Flexible'
      ? budget
      : 'Free resources only';

  return {
    name: sanitizeString(obj.name, 120),
    country: sanitizeString(obj.country, 120),
    university: sanitizeString(obj.university, 200),
    academicField: sanitizeString(obj.academicField, 80) as StudentProfile['academicField'],
    degreeProgram: sanitizeString(obj.degreeProgram, 200),
    semesterOrGradYear: sanitizeString(obj.semesterOrGradYear, 100),
    favoriteSubjects: sanitizeString(obj.favoriteSubjects, 400),
    personalInterests: sanitizeString(obj.personalInterests, 400),
    currentSkills: sanitizeString(obj.currentSkills, 600),
    careerInterests: sanitizeString(obj.careerInterests, 400),
    shortTermGoals: sanitizeString(obj.shortTermGoals, 400),
    longTermAmbitions: sanitizeString(obj.longTermAmbitions, 400),
    weeklyHours: sanitizeString(obj.weeklyHours, 80) || '6–8 hours/week',
    budgetLevel,
    preferredLanguage,
  };
}

function extractGroundingSources(response: GenerateContentResponse): GroundingSource[] {
  const chunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks;
  if (!Array.isArray(chunks)) return [];
  const seen = new Set<string>();
  const sources: GroundingSource[] = [];
  for (const chunk of chunks) {
    const uri = chunk?.web?.uri;
    const title = chunk?.web?.title;
    if (typeof uri === 'string' && /^https?:\/\//i.test(uri) && !seen.has(uri)) {
      seen.add(uri);
      sources.push({
        uri,
        title: typeof title === 'string' && title.trim() ? title.trim() : uri,
      });
    }
  }
  return sources;
}

function mapGeminiError(err: unknown): { status: number; message: string } {
  if (err instanceof ApiError) {
    return { status: err.status, message: err.message };
  }
  const message = err instanceof Error ? err.message : 'Unexpected server error.';
  if (message.includes('API_KEY_INVALID') || message.includes('400')) {
    return {
      status: 400,
      message: 'The Gemini API request was rejected. Please verify your API key in Settings > Secrets.',
    };
  }
  if (message.includes('PERMISSION_DENIED') || message.includes('403')) {
    return {
      status: 403,
      message: 'Permission denied by the Gemini API. Check your API key in Settings > Secrets.',
    };
  }
  if (message.includes('RESOURCE_EXHAUSTED') || message.includes('429')) {
    return {
      status: 429,
      message: 'Gemini API rate limit reached. Please wait a moment and try again.',
    };
  }
  return { status: 500, message };
}

async function withRetry<T>(fn: () => Promise<T>, maxRetries = 2): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastErr = err;
      const msg = err instanceof Error ? err.message : '';
      const isTransient = msg.includes('503') || msg.includes('500') || msg.includes('ECONNRESET');
      if (!isTransient || attempt === maxRetries) {
        throw err;
      }
      await new Promise((resolve) => setTimeout(resolve, 450 * (attempt + 1)));
    }
  }
  throw lastErr;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ status: 'ok', service: 'UniCareer AI' });
  });

  // Streaming SSE Counselling Chat
  app.post('/api/counsellor/chat', async (req: Request, res: Response) => {
    try {
      const ai = getGeminiClient();
      const body = (req.body ?? {}) as Record<string, unknown>;
      const rawMessages = Array.isArray(body.messages) ? body.messages : [];
      if (rawMessages.length === 0) {
        throw new ApiError(400, 'At least one conversation message is required.');
      }

      const modeId = VALID_MODES.has(body.activeMode as CounsellingModeId)
        ? (body.activeMode as CounsellingModeId)
        : 'career_discovery';
      const profile = sanitizeProfile(body.profile);
      const useWebSearch = Boolean(body.useWebSearch);

      const contents = rawMessages.slice(-24).map((msg) => {
        const m = (msg ?? {}) as Record<string, unknown>;
        const role = m.role === 'assistant' ? 'model' : 'user';
        const text = sanitizeString(m.content, 8000);
        return {
          role,
          parts: [{ text: text || ' ' }],
        };
      });

      const systemInstruction = buildSystemInstruction(profile, modeId);

      res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
      res.setHeader('Cache-Control', 'no-cache, no-transform');
      res.setHeader('Connection', 'keep-alive');
      res.flushHeaders?.();

      const streamResult = await withRetry(() =>
        ai.models.generateContentStream({
          model: MODEL_NAME,
          contents,
          config: {
            systemInstruction,
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            ...(useWebSearch ? { tools: [{ googleSearch: {} }] } : {}),
          },
        })
      );

      const sourcesMap = new Map<string, GroundingSource>();

      for await (const chunk of streamResult) {
        const c = chunk as GenerateContentResponse;
        const textChunk = c.text;
        if (textChunk) {
          res.write(`data: ${JSON.stringify({ type: 'chunk', text: textChunk })}\n\n`);
        }
        for (const src of extractGroundingSources(c)) {
          sourcesMap.set(src.uri, src);
        }
      }

      const sources = Array.from(sourcesMap.values());
      if (sources.length > 0) {
        res.write(`data: ${JSON.stringify({ type: 'sources', sources })}\n\n`);
      }
      res.write(`data: ${JSON.stringify({ type: 'done' })}\n\n`);
      res.end();
    } catch (err) {
      const { status, message } = mapGeminiError(err);
      if (!res.headersSent) {
        res.status(status).json({ error: message });
      } else {
        res.write(`data: ${JSON.stringify({ type: 'error', error: message })}\n\n`);
        res.end();
      }
    }
  });

  // Gradual Profile Extraction from Conversation
  app.post('/api/counsellor/extract-profile', async (req: Request, res: Response) => {
    try {
      const ai = getGeminiClient();
      const body = (req.body ?? {}) as Record<string, unknown>;
      const userMessage = sanitizeString(body.message, 3000);
      if (!userMessage) {
        res.json({ updates: {} });
        return;
      }

      const response = await withRetry(() =>
        ai.models.generateContent({
          model: MODEL_NAME,
          contents: `Extract any explicitly stated student profile facts from this message. Do not guess or invent facts that are not mentioned. Return empty strings for unmentioned fields.\n\nStudent message:\n"""${userMessage}"""`,
          config: {
            systemInstruction:
              'You extract structured student profile details strictly from what the student explicitly wrote. Leave unmentioned fields as empty strings.',
            responseMimeType: 'application/json',
            responseSchema: PROFILE_EXTRACTION_SCHEMA,
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          },
        })
      );

      const parsed = JSON.parse((response.text ?? '{}').trim()) as Record<string, string>;
      const updates: Partial<StudentProfile> = {};
      const keys: Array<keyof StudentProfile> = [
        'name',
        'country',
        'university',
        'academicField',
        'degreeProgram',
        'semesterOrGradYear',
        'favoriteSubjects',
        'personalInterests',
        'currentSkills',
        'careerInterests',
        'shortTermGoals',
        'longTermAmbitions',
      ];
      for (const k of keys) {
        if (typeof parsed[k] === 'string' && parsed[k].trim()) {
          updates[k] = parsed[k].trim() as never;
        }
      }
      if (
        parsed.detectedLanguage === 'Urdu' ||
        parsed.detectedLanguage === 'Roman Urdu'
      ) {
        updates.preferredLanguage = parsed.detectedLanguage;
      }

      res.json({ updates });
    } catch (err) {
      const { status, message } = mapGeminiError(err);
      res.status(status).json({ error: message });
    }
  });

  // Structured Mode Workspaces (Career Discovery, Comparison, Skill Gap, Roadmap, CV, Interview)
  app.post('/api/counsellor/structured', async (req: Request, res: Response) => {
    try {
      const ai = getGeminiClient();
      const body = (req.body ?? {}) as Record<string, unknown>;
      const task = sanitizeString(body.task, 60);
      const profile = sanitizeProfile(body.profile);

      const profileContext = JSON.stringify(profile, null, 2);
      const langNote = `Respond in ${profile.preferredLanguage || 'English'} using simple, friendly, honest, student-appropriate language. Never promise guaranteed jobs or high income. Respect their weekly time (${profile.weeklyHours}) and budget (${profile.budgetLevel}).`;

      let prompt = '';
      let schema: Record<string, unknown> | undefined;

      if (task === 'career_discovery') {
        const focusNote = sanitizeString(body.focusNote, 800);
        prompt = `Student Profile:\n${profileContext}\n\nExtra Focus Note: ${focusNote || 'None'}\n\nRecommend at least 3 suitable career options tailored to this student. Include all required details: description, required education, technical skills, soft skills, recommended certifications, possible job opportunities, growth opportunities, challenges/limitations, why it suits the student, and a verificationNote indicating what certification/local rules the student should verify. ${langNote}`;
        schema = CAREER_DISCOVERY_SCHEMA;
      } else if (task === 'career_comparison') {
        const careerA = sanitizeString(body.careerA, 150);
        const careerB = sanitizeString(body.careerB, 150);
        const careerC = sanitizeString(body.careerC, 150);
        if (!careerA || !careerB) {
          throw new ApiError(400, 'Please enter at least two career titles to compare.');
        }
        prompt = `Student Profile:\n${profileContext}\n\nCompare these professions side by side: ${careerA} vs ${careerB}${careerC ? ` vs ${careerC}` : ''}.\nInclude dimensions such as: Daily Work, Required Education & Certifications, Key Technical Skills, Important Soft Skills, Beginner Accessibility, Growth Path, Main Challenges & Limitations, and Fit for This Student. ${langNote}`;
        schema = CAREER_COMPARISON_SCHEMA;
      } else if (task === 'skill_gap') {
        const targetCareer = sanitizeString(body.targetCareer, 200);
        if (!targetCareer) {
          throw new ApiError(400, 'Please enter a target career for skill gap analysis.');
        }
        prompt = `Student Profile:\n${profileContext}\n\nTarget Career: ${targetCareer}\n\nPerform a thorough Skill Gap Analysis divided strictly into:\nA. alreadyHave (skills the student already has from their profile/degree)\nB. needsImprovement\nC. mustLearn\nD. recommendedTools (tools and software)\nInclude practical, low-cost improvement steps for every item and a realismNote. ${langNote}`;
        schema = SKILL_GAP_SCHEMA;
      } else if (task === 'roadmap') {
        const targetCareer = sanitizeString(body.targetCareer, 200);
        const timeframe = sanitizeString(body.timeframe, 40) || '3-month';
        if (!targetCareer) {
          throw new ApiError(400, 'Please specify a target career for your roadmap.');
        }
        prompt = `Student Profile:\n${profileContext}\n\nTarget Career: ${targetCareer}\nTimeframe: ${timeframe}\n\nCreate a realistic ${timeframe} personalized career roadmap designed for a student with ${profile.weeklyHours} and budget preference "${profile.budgetLevel}". Divide into 3 to 4 logical phases with learningObjectives, skillsToDevelop, recommendedCourses, practicalProjects, internshipAndCvTasks, interviewPrepTasks, and checkpoints. Note where course availability/dates need verification. ${langNote}`;
        schema = ROADMAP_SCHEMA;
      } else if (task === 'cv_review') {
        const targetRole = sanitizeString(body.targetRole, 200);
        const existingCv = sanitizeString(body.existingCv, 8000);
        if (!targetRole) {
          throw new ApiError(400, 'Please enter a target role or internship title.');
        }
        prompt = `Student Profile:\n${profileContext}\n\nTarget Role: ${targetRole}\nExisting CV / Notes Provided:\n${existingCv || 'No existing CV provided—build a clean student CV draft from the profile and realistic academic project placeholders marked [Add your project detail].'}\n\nGenerate:\n1. cvDraft: Clean Markdown student CV (never invent fake employers or fake grades—use clear placeholders where student details are missing).\n2. coverLetterDraft: Professional tailored student cover letter.\n3. strengths: What works well.\n4. improvements: Specific constructive improvements.\n5. atsTips: Practical presentation & formatting tips. ${langNote}`;
        schema = CV_REVIEW_SCHEMA;
      } else if (task === 'interview_questions') {
        const targetRole = sanitizeString(body.targetRole, 200);
        const interviewType = sanitizeString(body.interviewType, 100) || 'Internship Screening';
        if (!targetRole) {
          throw new ApiError(400, 'Please enter a target role to prepare interview questions.');
        }
        prompt = `Student Profile:\n${profileContext}\n\nTarget Role: ${targetRole}\nInterview Type: ${interviewType}\n\nGenerate 5 realistic entry-level / student interview questions tailored to this role and student profile, explaining what interviewers look for and a practical answering tip for each. ${langNote}`;
        schema = INTERVIEW_QUESTIONS_SCHEMA;
      } else if (task === 'interview_eval') {
        const targetRole = sanitizeString(body.targetRole, 200);
        const question = sanitizeString(body.question, 1000);
        const answer = sanitizeString(body.answer, 4000);
        if (!question || !answer) {
          throw new ApiError(400, 'Please select a question and enter your answer to evaluate.');
        }
        prompt = `Student Profile:\n${profileContext}\n\nTarget Role: ${targetRole || 'Entry-level role'}\nInterview Question: ${question}\nStudent Answer: ${answer}\n\nEvaluate this answer constructively and kindly. Highlight strengths, areas to improve, communication/presentation tips, and provide an improved sample answer tailored to a university student. ${langNote}`;
        schema = INTERVIEW_EVAL_SCHEMA;
      } else {
        throw new ApiError(400, 'Unsupported structured workspace task.');
      }

      const response = await withRetry(() =>
        ai.models.generateContent({
          model: MODEL_NAME,
          contents: prompt,
          config: {
            systemInstruction:
              'You are UniCareer AI, a supportive, honest university career counsellor. Return valid JSON matching the requested schema. Never invent job openings, fake credentials, or guaranteed income.',
            responseMimeType: 'application/json',
            responseSchema: schema,
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          },
        })
      );

      const data = JSON.parse((response.text ?? '{}').trim());
      res.json({ data });
    } catch (err) {
      const { status, message } = mapGeminiError(err);
      res.status(status).json({ error: message });
    }
  });

  // Dev vs Production Static / Vite Middleware
  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('*', (_req: Request, res: Response) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`UniCareer AI server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
