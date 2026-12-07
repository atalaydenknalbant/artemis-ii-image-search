import language from "./search-language.json" with {type:"json"};

const dictionaries = new WeakMap();
const crewDirectories = new WeakMap();
const stop = new Set(language.stopwords);
const observedTerms = new WeakMap();
export const words = value => value.normalize("NFKD").replace(/\p{M}/gu,"").toLowerCase()
  .replace(/[^\p{L}\p{N}]+/gu," ").trim();
export const featureKey = name => words(name).replace(/ (crater|basin)( crew designation)?$/,"");

// Only complete subject tags count. A photographer, a speaker or a name in the
// mission roster is not evidence that the person appears in this exposure.
export function crewDirectory(index) {
  if (crewDirectories.has(index)) return crewDirectories.get(index);
  const byName = new Map();
  for (const photo of index.photos) {
    for (const tag of photo.tags) {
      if (!tag.startsWith("crew:")) continue;
      const name = tag.slice(5).trim();
      const key = words(name);
      if (key && !byName.has(key)) byName.set(key, {name, photos:[]});
    }
  }
  const aliases = new Map();
  for (const [key, person] of byName) {
    for (const alias of new Set([key, ...key.split(" ")])) {
      aliases.set(alias, aliases.has(alias) && aliases.get(alias) !== person ? null : person);
    }
  }
  for (const photo of index.photos) {
    const depicted = new Set();
    for (const tag of photo.tags) {
      const person = byName.get(words(tag.replace(/^crew:/, "")));
      if (person) depicted.add(person);
    }
    for (const person of depicted) person.photos.push(photo);
  }
  for (const person of byName.values()) {
    person.photos.sort((a,b)=>(a.utc??"").localeCompare(b.utc??"") || a.id.localeCompare(b.id));
  }
  const directory = {byName, aliases};
  crewDirectories.set(index,directory);
  return directory;
}

function term(x) {
  if (x.length>5 && x.endsWith("ies")) x=x.slice(0,-3)+"y";
  else if (x.length>5 && x.endsWith("ing")) x=x.slice(0,-3);
  else if (x.length>4 && x.endsWith("ed")) x=x.slice(0,-2);
  else if (x.length>3 && x.endsWith("s") && !x.endsWith("ss")) x=x.slice(0,-1);
  if (x.length>4 && x.endsWith("e")) x=x.slice(0,-1);
  return x;
}
export function terms(value) {
  return new Set(words(value).split(" ").filter(token=>token.length>1 && !stop.has(token)).map(term));
}

export function photoTerms(photo) {
  // Older indexes stored terms produced by a project synonym list. Derive
  // literal coverage from the source fields using the same tokenizer as the query.
  if (!observedTerms.has(photo)) {
    const text = [photo.description, ...photo.tags, ...(photo.features ?? []), ...(photo.sources ?? []).map(s => s.text)];
    observedTerms.set(photo, terms(text.join(" ")));
  }
  return observedTerms.get(photo);
}

export function describesHolding(photo, object, holder) {
  const grammar=language.wristwear;
  const name="(?:"+holder+"|"+holder.split(" ").at(-1)+")";
  const subject=new RegExp(grammar.holder_subject.replaceAll("NAME",name));
  for (const sentence of photo.description.split(/[.!?;]/).map(words)) {
    for (const verb of sentence.matchAll(new RegExp(grammar.holding_verb,"g"))) {
      if (!subject.test(sentence.slice(0,verb.index).trim())) continue;
      const after=sentence.slice(verb.index+verb[0].length).trim().split(/\s+/).slice(0,12);
      if (terms(after.join(" ")).has(object)) return true;
    }
  }
  return false;
}

function wristwearQuery(tags) {
  const prefix = "wristwatch worn by ";
  const aliases = new Map();
  for (const tag of tags.keys()) {
    if (!tag.startsWith(prefix)) continue;
    const name = tag.slice(prefix.length);
    for (const alias of [name, ...name.split(" ")]) {
      // A shared given name or surname cannot establish an individual wearer.
      aliases.set(alias, aliases.has(alias) && aliases.get(alias) !== tag ? null : tag);
    }
  }
  const names = [...aliases].filter(([,tag])=>tag).map(([name])=>name).sort((a,b)=>b.length-a.length);
  const person = "(?:" + names.join("|") + ")";
  const people = person + "(?: (?:and|or) " + person + ")*";
  const grammar = language.wristwear;
  const compile = template => new RegExp(template.replaceAll("PEOPLE",people).replaceAll("NOUN",grammar.noun));
  const named = names.length ? grammar.named.map(compile) : [];
  const worn = compile(grammar.worn), reflected = compile(grammar.reflected);
  return key => {
    if (!tags.has("worn wristwatch") || !/\b(?:wrist ?watch(?:es)?|watch(?:es)?)\b/.test(key) ||
        /\b(?:without|not|never|isn t|aren t)\b/.test(key)) return [];
    const required = [];
    if (reflected.test(key)) required.push(["reflected wristwatch"]);
    for (const pattern of named) {
      const match = pattern.exec(key);
      if (!match) continue;
      const owners = match[1].split(/ (?:and|or) /).map(name=>aliases.get(name));
      return required.concat(match[1].includes(" or ") ? [owners] : owners.map(tag=>[tag]));
    }
    if (worn.test(key)) required.push(["worn wristwatch"]);
    return required;
  };
}
function dictionary(index) {
  if (dictionaries.has(index)) return dictionaries.get(index);
  const tags = new Map(), counts = new Map(), spellings = new Set();
  for (const photo of index.photos) {
    for (const tag of photo.tags) tags.set(words(tag),tag);
    for (const token of photoTerms(photo)) counts.set(token,(counts.get(token)??0)+1);
    for (const word of words([photo.description, ...photo.tags, ...(photo.features ?? [])].join(" ")).split(" ")) {
      spellings.add(word);
    }
  }
  const labels = new Map();
  for(const label of index.manifest.mapped_feature_names??[]) {
    const key=featureKey(label);if(!labels.has(key)||words(label)===key+" crater")labels.set(key,label);
  }
  const names = [...labels.keys()]
    .sort((a,b)=>b.length-a.length || a.localeCompare(b));
  const properCase = new Map();
  const vocabulary = ["NASA","Earth","Moon","Orion","Artemis II",
    ...labels.values(), ...[...crewDirectory(index).byName.values()].map(person=>person.name),
    ...[...tags.values()].filter(tag=>/^\p{Lu}[\p{L}\p{M}]+$/u.test(tag))];
  for (const label of vocabulary) {
    for (const word of label.match(/\p{Lu}[\p{L}\p{M}]*/gu) ?? []) properCase.set(word.toLowerCase(),word);
  }
  const incomplete = new Set();
  for (const word of spellings) {
    if (!/^[a-z]{5,24}$/.test(word)) continue;
    const variants = [];
    for (let i=0; i<word.length; i++) {
      variants.push(word.slice(0,i) + word.slice(i+1));
      if (i+1<word.length) variants.push(word.slice(0,i) + word[i+1] + word[i] + word.slice(i+2));
    }
    for (const variant of variants) {
      if (spellings.has(variant) || spellings.has(variant+"s")) continue;
      incomplete.add(variant);
    }
  }
  const dict = {tags, counts, names,labels, properCase, spellings, incomplete, watchScope:wristwearQuery(tags)};
  dictionaries.set(index,dict);
  return dict;
}

export function planQuery(index, query) {
  const original=query.trim(), key=words(original), dict=dictionary(index);
  const subject=key.replace(/^(?:(?:show|find)(?: me)? )?(?:all )?(?:photos?|photographs?|images?|pictures?) (?:of|showing) /,"")
    .replace(/^(?:(?:nasa|csa) )?astronaut /,"");
  const crewPerson=crewDirectory(index).aliases.get(subject) ?? null;
  const identified=/^(?:(?:nasa(?: (?:photo|image))?|photo|image)\s+)?(art002e\s*\d{6})$/i.exec(key);
  const nameMatches=[];
  for (const name of dict.names) {
    if ((" "+key+" ").includes(" "+name+" ") && !nameMatches.some(n=>(" "+n+" ").includes(" "+name+" "))) nameMatches.push(name);
  }
  const excluded=nameMatches.filter(n=>["without ","excluding ","except ","except for ","not "].some(p=>(" "+key+" ").includes(" "+p+n+" ")));
  const positive=nameMatches.filter(n=>!excluded.includes(n));
  // Give the embedder and reranker the same archive spelling for all case variants.
  let text=original.normalize("NFC").toLowerCase().replace(/\p{L}[\p{L}\p{M}]*/gu,word=>dict.properCase.get(word)??word)
    .replace(/^\p{Ll}/u,letter=>letter.toUpperCase());
  const tags=[...positive];
  const label=dict.tags.get(key);
  // An ordinary tag can help phrase the query. Other photos may show the same
  // object without carrying that tag. Only mapped features restrict the pool.
  if (!nameMatches.length && label && !key.includes(" ")) {
    const article=/^\p{Lu}/u.test(label)||/s$/i.test(label) ? "" : /^[aeiou]/i.test(label) ? "an " : "a ";
    text="A photo showing "+article+label;
  }
  const aspects=terms(original);
  for (const name of nameMatches) for (const token of terms(name)) aspects.delete(token);
  const weighted=[...aspects].map(token=>[token,Math.min(6,Math.log1p((index.photos.length+1)/((dict.counts.get(token)??0)+1)))]);
  // An explicit subject followed by an action can otherwise match on the setting alone.
  const head=/^(?:a|an|the) ([a-z]{3,}) [a-z]{3,}(?:ing|ed)\b/.exec(key)?.[1];
  const unknownHead=head && !stop.has(head) && !dict.counts.has(term(head)) ? head : null;
  const rearView=/\b(?:(?:seen|viewed|shown|pictured|photographed) from behind|(?:rear|back) view of|back of (?:his|her|their|the) head|(?:his |her |their )?back to (?:the )?camera|facing away)\b/.test(key);
  const labelFor=t=>dict.labels.get(t)??dict.tags.get(t)??t;
  const watchScope=dict.watchScope(key);
  const namedHolder = new RegExp(language.wristwear.named_holder).exec(key);
  const holder = namedHolder && dict.tags.get("crew "+namedHolder[1])?.startsWith("crew:") &&
    !/\b(?:or|without|not|never)\b/.test(key) ? namedHolder[1] : null;
  const phrase = watchScope.length ? key : holder ? "and holding "+namedHolder[2] : "";
  const held = new RegExp(language.wristwear.held_object).exec(phrase);
  const heldObject = held && !/\b(?:and|or)\b/.test(held[0].split("holding ")[1]) ? term(held[1]) : null;
  const unfamiliar = key.split(" ").filter(w=>/^[a-z]{4,32}$/.test(w) && !dict.spellings.has(w) && !stop.has(w));
  const spellingCandidates=unfamiliar.map(word=>({word,incomplete:dict.incomplete.has(word)}));
  return {text,tags,spellingCandidates,displayTags:tags.map(labelFor),excludedLabels:excluded.map(labelFor),names:positive,excluded,any:positive.length>1&&/\bor\b/.test(key),weights:weighted,rearView,watchScope,heldObject,holder,totalWeight:weighted.reduce((a,x)=>a+x[1],0),
    identifier:identified?.[1].replace(/\s/g,"").toUpperCase()??null,crewPerson,unknownHead};
}

export function hasTags(photo, required, excluded=[], any=false) {
  if (!required.length && !excluded.length) return true;
  const labels=[...photo.tags,...(photo.features??[])];
  const keys=new Set(labels.flatMap(label=>[words(label),featureKey(label)]));
  return !excluded.some(t=>keys.has(t)) && (!required.length || (any ? required.some(t=>keys.has(t)) : required.every(t=>keys.has(t))));
}

export function confirmsView(photo,plan) {
  if (plan.watchScope?.length) {
    const labels = photo.tags.map(words);
    if (!plan.watchScope.every(group=>group.some(tag=>labels.includes(tag)))) return false;
  }
  if(!plan.rearView)return true;
  const evidence=words([photo.description,...photo.tags,...(photo.sources??[]).map(s=>s.text)].join(" "));
  return /\b(?:from behind|rear view|back view|facing away|back to (?:the )?camera|back of (?:his|her|their|the|a)(?: [a-z]+)? head|back of head)\b/.test(evidence);
}

export function eligiblePhotos(ordered, plan) {
  const scoped = plan.tags.length || plan.excluded.length || plan.rearView || plan.watchScope.length;
  const eligible = scoped ? ordered.filter(({photo}) =>
    hasTags(photo, plan.tags, plan.excluded, plan.any) && confirmsView(photo, plan)) : ordered;
  if (!plan.heldObject) return eligible;

  const pictured = plan.holder
    ? eligible.filter(({photo}) => hasTags(photo, [plan.holder]) && describesHolding(photo, plan.heldObject, plan.holder))
    : eligible.filter(({photo}) => terms([photo.description, ...photo.tags].join(" ")).has(plan.heldObject));
  return pictured.length ? pictured : eligible;
}

export function visualIntent(index, query, plan, allowUnseen=false) {
  if (plan.identifier || plan.crewPerson || plan.names.length || plan.excluded.length || plan.watchScope.length ||
      plan.holder || plan.heldObject || plan.rearView || (plan.unknownHead && !allowUnseen) || !plan.weights.length) return null;
  const phrase = words(query)
    .replace(/^(?:(?:show|find)(?: me)? )?(?:(?:all|some|a|an|the) )?(?:photos?|pictures?|images?|photographs?) (?:of|showing) /, "")
    .replace(/^(?:show|find)(?: me)? /, "").replace(/^(?:a|an|the) /, "");
  if (!phrase || /\b(?:not|without|except|excluding|never|neither|no)\b/.test(phrase)) return null;
  for (const alias of crewDirectory(index).aliases.keys()) {
    if ((" "+phrase+" ").includes(" "+alias+" ")) return null;
  }
  const dict=dictionary(index);
  const clauses=phrase.split(/\b(?:and|or|with|on|in|under|above|behind|beside|holding|wearing)\b/)
    .map(s=>s.trim().split(/\s+/).filter(w=>w && !stop.has(w))).filter(c=>c.length);
  const unknownHeads=clauses.map(c=>c.at(-1)).filter(w=>!dict.counts.has(term(w)));
  const known=plan.weights.some(([token])=>dict.counts.has(token));
  if (clauses.length>1 && !known && !allowUnseen) return null;
  return {phrase, terms:plan.weights.map(([token])=>token), simple:clauses.length===1 && plan.weights.length<=3,
    focus:known && unknownHeads.length ? unknownHeads.join(" ") : "",
    attested:plan.weights.every(([token])=>dict.counts.has(token))};
}

export function shortlist(ordered, policy) {
  const hits=ordered.slice(0,policy.shortlist), seen=new Set(hits.map(h=>h.photo.id));
  const backed=ordered.filter(h=>h.photo.sources?.length).slice(0,policy.source_shortlist);
  return hits.concat(backed.filter(h=>!seen.has(h.photo.id)));
}
