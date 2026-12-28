export interface LivenessPrompt {
  id: string;
  lang: "en" | "ar";
  text: string;
  expectedHint: string;
}

const EN_PHRASES = [
  "Repeat: amber falcon seven two — pause — then nine one",
  "Say the digits backward: 4 8 1 6, then pause, then Dubai",
  "Speak slowly: north gate, pause, code five zero three",
  "Reverse and pause: echo three nine, then lima two",
];

const AR_PHRASES = [
  "أعد: صقر ذهبي سبعة اثنان — توقف — ثم تسعة واحد",
  "انطق الأرقام عكسياً: ٤ ٨ ١ ٦ ثم توقف ثم دبي",
  "تحدث ببطء: البوابة الشمالية، توقف، الرمز خمسة صفر ثلاثة",
  "اعكس ثم توقف: صدى ثلاثة تسعة، ثم اثنان",
];

export function randomPrompt(lang: "en" | "ar"): LivenessPrompt {
  const list = lang === "ar" ? AR_PHRASES : EN_PHRASES;
  const text = list[Math.floor(Math.random() * list.length)];
  return {
    id: `CH-${Date.now().toString(36).toUpperCase()}`,
    lang,
    text,
    expectedHint: lang === "ar" ? "توقف واضح ثم إكمال العبارة" : "Clear pause, then complete the phrase",
  };
}

export const HUMAN_LATENCY_MS = 320;
export const CLONE_LATENCY_MS = 950;
export const LATENCY_PASS_MS = 650;
