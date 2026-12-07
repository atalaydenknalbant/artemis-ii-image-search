const dictionaries = new WeakMap();
const crewDirectories = new WeakMap();
export const words = value => value.normalize("NFKD").replace(/\p{M}/gu,"").toLowerCase()
  .replace(/[^\p{L}\p{N}]+/gu," ").trim();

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

function spellingDictionary(index) {
  if(dictionaries.has(index)) return dictionaries.get(index);
  const spellings=new Set();
  for(const photo of index.photos) {
    const text=[photo.description,...photo.tags,...(photo.features??[])].join(" ");
    for(const word of words(text).split(" ")) spellings.add(word);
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
  const dictionary={spellings,incomplete};
  dictionaries.set(index,dictionary);
  return dictionary;
}

export function planQuery(index,query) {
  const text=query.trim(), key=words(text);
  const subject=key.replace(/^(?:(?:show|find)(?: me)? )?(?:all )?(?:photos?|photographs?|images?|pictures?) (?:of|showing) /,"")
    .replace(/^(?:(?:nasa|csa) )?astronaut /,"");
  const crewPerson=crewDirectory(index).aliases.get(subject) ?? null;
  const identified=/^(?:(?:nasa(?: (?:photo|image))?|photo|image)\s+)?(art002e\s*\d{6})$/i.exec(key);
  const identifier=identified?.[1].replace(/\s/g,"").toUpperCase()??null;
  const spellingCandidates=[];
  if(!identifier && !crewPerson) {
    const dict=spellingDictionary(index);
    for(const word of key.split(" ")) {
      if(/^[a-z]{4,32}$/.test(word) && !dict.spellings.has(word))
        spellingCandidates.push({word,incomplete:dict.incomplete.has(word)});
    }
  }
  return {text,identifier,crewPerson,spellingCandidates};
}
