import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const SCRIPTS_DIR = path.join(__dirname, "scripts");
const CONFIG_PATH = path.join(__dirname, "config.json");
const ENV_PATH = path.join(__dirname, ".env");

const MAX_HISTORY_TURNS = 8;
const SESSION_TTL_MS = 30 * 60 * 1000;
const sessions = new Map();

/** Load key=value pairs from .env without overriding already-set process.env vars. */
function loadEnvFile(filePath) {
  if (!fs.existsSync(filePath)) return;
  const lines = fs.readFileSync(filePath, "utf8").split(/\r?\n/);
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const eqIndex = line.indexOf("=");
    if (eqIndex <= 0) continue;
    const key = line.slice(0, eqIndex).trim();
    let value = line.slice(eqIndex + 1).trim();
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }
    if (!(key in process.env)) {
      process.env[key] = value;
    }
  }
}

function loadConfig() {
  const defaults = {
    port: 3456,
    aiProvider: "gemini",
    geminiModel: "gemini-3.5-flash-lite",
    openaiModel: "gpt-4o-mini",
    systemPrompt:
      "Você é um assistente de voz conectado a uma Alexa no Brasil. Responda sempre em português do Brasil, de forma curta e natural para ser lida em voz alta.",
  };
  if (!fs.existsSync(CONFIG_PATH)) return defaults;
  try {
    const parsed = JSON.parse(fs.readFileSync(CONFIG_PATH, "utf8"));
    return { ...defaults, ...parsed };
  } catch {
    return defaults;
  }
}

loadEnvFile(ENV_PATH);
const config = loadConfig();

const isDryRun = () => (process.env.DRY_RUN || "false").toLowerCase() === "true";
const isPcCommandsEnabled = () =>
  (process.env.ENABLE_PC_COMMANDS_IN_SKILL || "true").toLowerCase() !== "false";
const getAiProvider = () =>
  (process.env.AI_PROVIDER || config.aiProvider || "gemini").toLowerCase();

function cleanForSpeech(text) {
  return String(text || "")
    .replace(/[*_`#>-]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function buildAlexaResponse(speechText, { shouldEndSession = false, repromptText = null } = {}) {
  const cleanText = cleanForSpeech(speechText) || "Certo.";
  const response = {
    version: "1.0",
    response: {
      outputSpeech: {
        type: "PlainText",
        text: cleanText,
      },
      shouldEndSession,
    },
  };

  if (!shouldEndSession && repromptText) {
    response.response.reprompt = {
      outputSpeech: {
        type: "PlainText",
        text: cleanForSpeech(repromptText),
      },
    };
  }

  return response;
}

function pruneExpiredSessions() {
  const now = Date.now();
  for (const [id, entry] of sessions.entries()) {
    if (now - entry.updatedAt > SESSION_TTL_MS) {
      sessions.delete(id);
    }
  }
}

function getSessionHistory(sessionId) {
  pruneExpiredSessions();
  if (!sessionId) return [];
  const entry = sessions.get(sessionId);
  if (!entry) return [];
  entry.updatedAt = Date.now();
  return entry.history;
}

function appendSessionTurn(sessionId, userText, assistantText) {
  if (!sessionId) return;
  const entry = sessions.get(sessionId) || { updatedAt: Date.now(), history: [] };
  entry.updatedAt = Date.now();
  entry.history.push({ role: "user", text: userText });
  entry.history.push({ role: "assistant", text: assistantText });
  const maxItems = MAX_HISTORY_TURNS * 2;
  if (entry.history.length > maxItems) {
    entry.history = entry.history.slice(-maxItems);
  }
  sessions.set(sessionId, entry);
}

async function askGemini(question, history) {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return "A chave da API do Gemini ainda não foi configurada no arquivo ponto env do seu computador.";
  }

  const model = process.env.GEMINI_MODEL || config.geminiModel || "gemini-3.5-flash-lite";
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`;

  const contents = [
    ...history.map((turn) => ({
      role: turn.role === "assistant" ? "model" : "user",
      parts: [{ text: turn.text }],
    })),
    { role: "user", parts: [{ text: question }] },
  ];

  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      systemInstruction: { parts: [{ text: config.systemPrompt }] },
      contents,
      generationConfig: {
        temperature: 0.7,
        maxOutputTokens: 350,
      },
    }),
  });

  if (!res.ok) {
    const errBody = await res.text();
    throw new Error(`Gemini API ${res.status}: ${errBody.slice(0, 200)}`);
  }

  const data = await res.json();
  const reply = data?.candidates?.[0]?.content?.parts
    ?.map((p) => p.text || "")
    .join(" ")
    .trim();

  return reply || "Não recebi uma resposta do Gemini agora.";
}

async function askOpenAI(question, history) {
  const apiKey = process.env.OPENAI_API_KEY;
  if (!apiKey) {
    return "A chave da API da OpenAI ainda não foi configurada no arquivo ponto env do seu computador.";
  }

  const model = process.env.OPENAI_MODEL || config.openaiModel || "gpt-4o-mini";
  const messages = [
    { role: "system", content: config.systemPrompt },
    ...history.map((turn) => ({
      role: turn.role === "assistant" ? "assistant" : "user",
      content: turn.text,
    })),
    { role: "user", content: question },
  ];

  const res = await fetch("https://api.openai.com/v1/chat/completions", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model,
      messages,
      temperature: 0.7,
      max_tokens: 350,
    }),
  });

  if (!res.ok) {
    const errBody = await res.text();
    throw new Error(`OpenAI API ${res.status}: ${errBody.slice(0, 200)}`);
  }

  const data = await res.json();
  return data?.choices?.[0]?.message?.content?.trim() || "Não recebi uma resposta da OpenAI agora.";
}

async function askAI(question, sessionId) {
  const history = getSessionHistory(sessionId);
  const answer =
    getAiProvider() === "openai"
      ? await askOpenAI(question, history)
      : await askGemini(question, history);
  appendSessionTurn(sessionId, question, answer);
  return answer;
}

const PC_INTENT_SCRIPTS = {
  ModoTrabalhoIntent: {
    script: "modo-trabalho.ps1",
    reply: "Ativando o modo trabalho no seu PC.",
    endSession: true,
  },
  TravarPCIntent: {
    script: "travar-pc.ps1",
    reply: "Computador bloqueado.",
    endSession: true,
  },
  LimparPCIntent: {
    script: "limpar-pc.ps1",
    reply: "Limpeza de arquivos temporários executada no seu PC.",
    endSession: false,
  },
  SuspenderPCIntent: {
    script: "suspender-pc.ps1",
    reply: "Colocando o computador em suspensão.",
    endSession: true,
  },
  DesligarPCIntent: {
    script: "desligar-pc.ps1",
    reply: "Desligando o computador em cinco segundos.",
    endSession: true,
  },
};

function runPowerShellScript(scriptName, { dryRun = isDryRun() } = {}) {
  const scriptPath = path.join(SCRIPTS_DIR, scriptName);
  const dryRunArg = dryRun ? " -DryRun" : "";
  const psCommand = `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; & '${scriptPath.replace(/'/g, "''")}'${dryRunArg}`;
  const args = ["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", psCommand];

  return new Promise((resolve, reject) => {
    execFile("powershell.exe", args, { windowsHide: true, timeout: 20000, encoding: "utf8" }, (err, stdout, stderr) => {
      if (err) {
        reject(new Error(stderr || err.message));
        return;
      }
      resolve(stdout.trim());
    });
  });
}

async function handleAlexaPayload(payload, options = {}) {
  const reqType = payload?.request?.type;
  const sessionId = payload?.session?.sessionId || null;

  if (reqType === "LaunchRequest") {
    return buildAlexaResponse(
      "Assistente conectado ao seu PC. Pode fazer qualquer pergunta ou pedir um comando como modo trabalho, limpar ou travar o PC.",
      {
        shouldEndSession: false,
        repromptText: "O que você gostaria de perguntar ou fazer no PC?",
      }
    );
  }

  if (reqType === "SessionEndedRequest") {
    if (sessionId) sessions.delete(sessionId);
    return { version: "1.0", response: {} };
  }

  if (reqType === "IntentRequest") {
    const intentName = payload?.request?.intent?.name;

    if (intentName === "AMAZON.HelpIntent") {
      return buildAlexaResponse(
        "Você pode fazer qualquer pergunta para a inteligência artificial, ou pedir comandos como modo trabalho, travar o PC, limpar o PC, suspender ou desligar o PC.",
        { shouldEndSession: false, repromptText: "Como posso ajudar?" }
      );
    }

    if (
      intentName === "AMAZON.StopIntent" ||
      intentName === "AMAZON.CancelIntent" ||
      intentName === "AMAZON.NavigateHomeIntent"
    ) {
      if (sessionId) sessions.delete(sessionId);
      return buildAlexaResponse("Até mais!", { shouldEndSession: true });
    }

    if (intentName in PC_INTENT_SCRIPTS) {
      if (!isPcCommandsEnabled()) {
        return buildAlexaResponse("Os comandos de PC estão desativados na configuração do servidor.", {
          shouldEndSession: false,
        });
      }
      const action = PC_INTENT_SCRIPTS[intentName];
      try {
        const output = await runPowerShellScript(action.script, {
          dryRun: options.dryRun ?? isDryRun(),
        });
        const message = output || action.reply;
        return buildAlexaResponse(message, { shouldEndSession: action.endSession });
      } catch (err) {
        console.error(`[PC Command Error] ${intentName}:`, err.message);
        return buildAlexaResponse("Não consegui executar esse comando no computador.", {
          shouldEndSession: false,
        });
      }
    }

    if (intentName === "PerguntaIntent") {
      const question = payload?.request?.intent?.slots?.pergunta?.value?.trim();
      if (!question) {
        return buildAlexaResponse("Não entendi sua pergunta. Pode repetir?", {
          shouldEndSession: false,
          repromptText: "Qual é a sua pergunta?",
        });
      }
      try {
        const answer = await askAI(question, sessionId);
        return buildAlexaResponse(answer, {
          shouldEndSession: false,
          repromptText: "Quer perguntar mais alguma coisa?",
        });
      } catch (err) {
        console.error("[AI Error]", err.message);
        return buildAlexaResponse("Tive um problema ao consultar a inteligência artificial agora. Tente novamente.", {
          shouldEndSession: false,
        });
      }
    }

    if (intentName === "AMAZON.FallbackIntent") {
      return buildAlexaResponse(
        "Não peguei direito. Diga por exemplo: pergunte qual a diferença entre S S D e H D, ou diga modo trabalho.",
        { shouldEndSession: false, repromptText: "O que você quer perguntar?" }
      );
    }

    return buildAlexaResponse("Comando não reconhecido. Pode tentar de outro jeito?", {
      shouldEndSession: false,
    });
  }

  return buildAlexaResponse("Tipo de requisição não suportado.", { shouldEndSession: true });
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let totalBytes = 0;
    req.on("data", (chunk) => {
      totalBytes += chunk.length;
      if (totalBytes > 1024 * 1024) {
        reject(new Error("Payload too large"));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => {
      try {
        const raw = Buffer.concat(chunks).toString("utf8");
        resolve(raw ? JSON.parse(raw) : {});
      } catch {
        reject(new Error("Invalid JSON"));
      }
    });
    req.on("error", reject);
  });
}

export function createServer(options = {}) {
  return http.createServer(async (req, res) => {
    const urlPath = (req.url || "/").split("?")[0];
    const provider = getAiProvider();
    const dryRun = options.dryRun ?? isDryRun();

    if (req.method === "GET" && urlPath === "/health") {
      const configured =
        provider === "openai" ? Boolean(process.env.OPENAI_API_KEY) : Boolean(process.env.GEMINI_API_KEY);
      res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
      res.end(
        JSON.stringify({
          ok: true,
          provider,
          aiConfigured: configured,
          pcCommandsEnabled: isPcCommandsEnabled(),
          dryRun,
        })
      );
      return;
    }

    if (req.method === "POST" && (urlPath === "/" || urlPath === "/alexa")) {
      try {
        const payload = await readJsonBody(req);
        const result = await handleAlexaPayload(payload, { dryRun });
        res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
        res.end(JSON.stringify(result));
      } catch (err) {
        console.error("[HTTP Error]", err.message);
        res.writeHead(400, { "Content-Type": "application/json; charset=utf-8" });
        res.end(JSON.stringify({ error: err.message }));
      }
      return;
    }

    res.writeHead(404, { "Content-Type": "application/json; charset=utf-8" });
    res.end(JSON.stringify({ error: "Not found" }));
  });
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === path.resolve(__filename);
if (isMain) {
  const port = Number(process.env.PORT || config.port || 3456);
  const host = process.env.HOST || "0.0.0.0";
  const server = createServer();
  server.listen(port, host, () => {
    console.log(`[Alexa PC & AI Hub] Rodando em http://${host}:${port}`);
    console.log(`[Alexa PC & AI Hub] Provedor de IA: ${getAiProvider()} (DRY_RUN=${isDryRun()})`);
  });
}
