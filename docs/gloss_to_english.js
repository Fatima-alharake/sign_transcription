/**
 * Lightweight, 100% client-side ASL gloss-to-English formatter tailored to
 * the 100-class WLASL vocabulary.
 */

const TIME_MARKERS = {
  now: { tense: "present_cont", adverb: "now" },
  later: { tense: "future", adverb: "later" },
  thursday: { tense: "future", adverb: "on Thursday" },
  before: { tense: "past", adverb: "before" },
  last: { tense: "past", adverb: "last time" },
};

const WH_WORDS = new Set(["who", "what", "how"]);
const PEOPLE_SUBJECTS = new Set([
  "mother", "cousin", "woman", "man", "son", "doctor", "secretary", "family",
]);

const VERBS = {
  want: { base: "want", ing: "wanting", past: "wanted", takesInfinitive: true },
  need: { base: "need", ing: "needing", past: "needed", takesInfinitive: true },
  like: { base: "like", ing: "liking", past: "liked", takesInfinitive: true },
  enjoy: { base: "enjoy", ing: "enjoying", past: "enjoyed", takesGerund: true },
  can: { base: "can", ing: "being able to", past: "could", modal: true },
  finish: { base: "finish", ing: "finishing", past: "finished", takesGerund: true },
  decide: { base: "decide", ing: "deciding", past: "decided", takesInfinitive: true },
  go: { base: "go", ing: "going", past: "went", prep: "to" },
  drink: { base: "drink", ing: "drinking", past: "drank" },
  eat: { base: "eat", ing: "eating", past: "ate" },
  walk: { base: "walk", ing: "walking", past: "walked" },
  study: { base: "study", ing: "studying", past: "studied" },
  work: { base: "work", ing: "working", past: "worked" },
  play: { base: "play", ing: "playing", past: "played" },
  cook: { base: "cook", ing: "cooking", past: "cooked" },
  dance: { base: "dance", ing: "dancing", past: "danced" },
  help: { base: "help", ing: "helping", past: "helped" },
  meet: { base: "meet", ing: "meeting", past: "met" },
  give: { base: "give", ing: "giving", past: "gave" },
  tell: { base: "tell", ing: "telling", past: "told" },
  forget: { base: "forget", ing: "forgetting", past: "forgot" },
  graduate: { base: "graduate", ing: "graduating", past: "graduated" },
  change: { base: "change", ing: "changing", past: "changed" },
  cheat: { base: "cheat", ing: "cheating", past: "cheated" },
  paint: { base: "paint", ing: "painting", past: "painted" },
  pull: { base: "pull", ing: "pulling", past: "pulled" },
  kiss: { base: "kiss", ing: "kissing", past: "kissed" },
  bowling: { base: "go bowling", ing: "bowling", past: "went bowling" },
};

const ADJECTIVES = new Set([
  "fine", "deaf", "hearing", "tall", "short", "thin", "full", "hot", "cool",
  "dark", "wrong", "right", "same", "all", "many",
  "black", "blue", "brown", "orange", "pink", "purple", "white",
]);

const NO_ARTICLE_NOUNS = new Set([
  "clothes", "candy", "corn", "paper", "medicine", "africa",
  "thanksgiving", "basketball", "language", "family", "time", "work", "school",
  "bed", "home",
]);

const SPECIAL_DESTINATIONS = {
  school: "school",
  bed: "bed",
  city: "the city",
  africa: "Africa",
};

function withArticle(word) {
  if (NO_ARTICLE_NOUNS.has(word) || ADJECTIVES.has(word)) return word;
  const article = /^[aeiou]/i.test(word) ? "an" : "a";
  return `${article} ${word}`;
}

function formatObjectTokens(tokens, prevVerb) {
  if (tokens.length === 0) return "";
  const out = [];
  for (let i = 0; i < tokens.length; i++) {
    const w = tokens[i];
    if (prevVerb === "go" && i === 0 && SPECIAL_DESTINATIONS[w]) {
      out.push(`to ${SPECIAL_DESTINATIONS[w]}`);
      continue;
    }
    if (prevVerb === "go" && i === 0 && !ADJECTIVES.has(w)) {
      out.push(`to ${withArticle(w)}`);
      continue;
    }
    if (ADJECTIVES.has(w)) {
      // e.g. "blue shirt" -> "a blue shirt"
      if (i + 1 < tokens.length && !ADJECTIVES.has(tokens[i + 1]) && !VERBS[tokens[i + 1]]) {
        const next = tokens[i + 1];
        if (!NO_ARTICLE_NOUNS.has(next)) {
          const article = /^[aeiou]/i.test(w) ? "an" : "a";
          out.push(`${article} ${w} ${next}`);
          i += 1;
          continue;
        }
      }
      out.push(w);
    } else {
      out.push(withArticle(w));
    }
  }
  return out.join(" ");
}

function capitalise(str) {
  if (!str) return "";
  return str.charAt(0).toUpperCase() + str.slice(1);
}

/**
 * Convert an array of ASL gloss strings into a coherent English sentence.
 * @param {string[]} rawWords
 * @returns {string}
 */
export function formatGlossesToEnglish(rawWords) {
  if (!rawWords || rawWords.length === 0) return "";
  const words = rawWords.map((w) => w.trim().toLowerCase()).filter(Boolean);
  if (words.length === 0) return "";

  // Exact common idioms
  const joined = words.join(" ");
  if (joined === "what time") return "What time is it?";
  if (joined === "yes") return "Yes.";
  if (joined === "no") return "No.";

  let prefix = "";
  const remaining = [];
  let tense = "present";
  let timeAdverb = "";
  let negated = false;
  let whWord = null;

  for (const w of words) {
    if (w === "yes" && remaining.length === 0 && !prefix) {
      prefix = "Yes, ";
    } else if (w === "no") {
      negated = true;
    } else if (TIME_MARKERS[w]) {
      tense = TIME_MARKERS[w].tense;
      timeAdverb = TIME_MARKERS[w].adverb;
    } else if (WH_WORDS.has(w) && !whWord) {
      whWord = w;
    } else {
      remaining.push(w);
    }
  }

  if (remaining.length === 0) {
    if (whWord === "who") return `${prefix}Who is it?`;
    if (whWord === "what") return `${prefix}What is it?`;
    if (whWord === "how") return `${prefix}How are you?`;
    if (negated) return `${prefix}No.`;
    if (timeAdverb) return capitalise(`${prefix}${timeAdverb}.`);
    return "";
  }

  // Handle WH-questions
  if (whWord) {
    const rest = remaining;
    if (whWord === "what" && rest[0] === "time") {
      return `${prefix}What time is it?`;
    }
    if (whWord === "who") {
      if (rest.length === 1 && PEOPLE_SUBJECTS.has(rest[0])) {
        return `${prefix}Who is the ${rest[0]}?`;
      }
      if (VERBS[rest[0]]) {
        const v = VERBS[rest[0]];
        const obj = formatObjectTokens(rest.slice(1), rest[0]);
        return `${prefix}Who ${tense === "future" ? "will " + v.base : v.base + "s"}${obj ? " " + obj : ""}?`;
      }
      return `${prefix}Who is ${formatObjectTokens(rest, null)}?`;
    }
    if (whWord === "what") {
      if (VERBS[rest[0]]) {
        const v = VERBS[rest[0]];
        const aux = tense === "future" ? "will" : tense === "past" ? "did" : "do";
        const obj = formatObjectTokens(rest.slice(1), rest[0]);
        return `${prefix}What ${aux} you ${v.base}${obj ? " " + obj : ""}?`;
      }
      return `${prefix}What is ${formatObjectTokens(rest, null)}?`;
    }
    if (whWord === "how") {
      if (VERBS[rest[0]]) {
        const v = VERBS[rest[0]];
        const obj = formatObjectTokens(rest.slice(1), rest[0]);
        return `${prefix}How do I ${v.base}${obj ? " " + obj : ""}?`;
      }
      return `${prefix}How is ${formatObjectTokens(rest, null)}?`;
    }
  }

  // Identify optional explicit subject (e.g. "mother", "doctor")
  let subject = "I";
  let body = remaining;
  if (PEOPLE_SUBJECTS.has(remaining[0]) && remaining.length > 1) {
    subject = `my ${remaining[0]}`;
    body = remaining.slice(1);
  }

  const first = body[0];
  let sentenceBody = "";

  if (VERBS[first]) {
    const v1 = VERBS[first];
    const rest = body.slice(1);

    // Chained verb: e.g. "want eat pizza" -> "I want to eat pizza"
    let restPhrase = "";
    if (rest.length > 0 && VERBS[rest[0]]) {
      const v2 = VERBS[rest[0]];
      const obj = formatObjectTokens(rest.slice(1), rest[0]);
      if (v1.takesInfinitive) {
        restPhrase = `to ${v2.base}${obj ? " " + obj : ""}`;
      } else if (v1.takesGerund) {
        restPhrase = `${v2.ing}${obj ? " " + obj : ""}`;
      } else {
        restPhrase = `${v2.base}${obj ? " " + obj : ""}`;
      }
    } else {
      restPhrase = formatObjectTokens(rest, first);
    }

    if (v1.modal) {
      const modalWord = tense === "past" ? v1.past : v1.base;
      const negPart = negated ? (modalWord === "can" ? "cannot" : `${modalWord} not`) : modalWord;
      sentenceBody = `${subject} ${negPart}${restPhrase ? " " + restPhrase : ""}`;
    } else if (negated) {
      const aux = tense === "future" ? "will not" : tense === "past" ? "did not" : subject === "I" ? "don't" : "doesn't";
      sentenceBody = `${subject} ${aux} ${v1.base}${restPhrase ? " " + restPhrase : ""}`;
    } else if (tense === "future") {
      sentenceBody = `${subject} will ${v1.base}${restPhrase ? " " + restPhrase : ""}`;
    } else if (tense === "present_cont") {
      const be = subject === "I" ? "am" : "is";
      sentenceBody = `${subject} ${be} ${v1.ing}${restPhrase ? " " + restPhrase : ""}`;
    } else if (tense === "past") {
      sentenceBody = `${subject} ${v1.past}${restPhrase ? " " + restPhrase : ""}`;
    } else {
      const verbForm = subject === "I" ? v1.base : `${v1.base}s`;
      sentenceBody = `${subject} ${verbForm}${restPhrase ? " " + restPhrase : ""}`;
    }
  } else if (ADJECTIVES.has(first) && body.length === 1) {
    const be = tense === "future" ? "will be" : tense === "past" ? "was" : subject === "I" ? "am" : "is";
    const negPart = negated ? " not" : "";
    sentenceBody = `${subject} ${be}${negPart} ${first}`;
  } else {
    // Noun phrase without explicit verb -> "I have ..." or "It is ..."
    const nounPhrase = formatObjectTokens(body, null);
    if (PEOPLE_SUBJECTS.has(first)) {
      const be = tense === "future" ? "will be" : tense === "past" ? "was" : "is";
      sentenceBody = `${negated ? "No, " : ""}that ${be} ${nounPhrase}`;
    } else {
      const verb = tense === "future" ? "will have" : tense === "past" ? "had" : "have";
      const negPart = negated ? (tense === "future" ? "will not have" : "don't have") : verb;
      sentenceBody = `${subject} ${negPart} ${nounPhrase}`;
    }
  }

  if (timeAdverb) {
    sentenceBody = `${sentenceBody} ${timeAdverb}`;
  }

  return `${capitalise(prefix + sentenceBody)}.`;
}
