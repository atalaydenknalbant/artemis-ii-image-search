let vocabulary;


export function loadVocabulary() {
  if (!vocabulary) vocabulary = fetch("/visual-lexicon.json").then(async response => {
    if (!response.ok) throw new Error("Could not load the search vocabulary.");
    const data = await response.json();
    return {words:new Set(data.words.split(" ")), senses:data.senses, inflections:data.inflections};
  }).catch(error => { vocabulary=undefined; throw error; });
  return vocabulary;
}

function lemma(word, lexicon) {
  const options = [Object.hasOwn(lexicon.inflections,word) ? lexicon.inflections[word] : null, word];
  if (word.endsWith("ies")) options.push(word.slice(0,-3)+"y");
  if (word.endsWith("es")) options.push(word.slice(0,-2));
  if (word.endsWith("s")) options.push(word.slice(0,-1));
  return options.find(w=>w && Object.hasOwn(lexicon.senses,w)) || options.find(w=>lexicon.words.has(w)) || word;
}

export function spellingIssue(plan, lexicon) {
  for(const {word,incomplete} of plan.spellingCandidates) {
    if(lexicon.words.has(lemma(word,lexicon))) continue;
    if(incomplete) return {word};
    for(let i=0;i<word.length;i++) {
      if(i+1<word.length) {
        const swap=word.slice(0,i)+word[i+1]+word[i]+word.slice(i+2);
        if(Object.hasOwn(lexicon.senses,swap)) return {word};
      }
      if(word[i]===word[i+1]) {
        const shorter=word.slice(0,i)+word.slice(i+1);
        if(Object.hasOwn(lexicon.senses,shorter)) return {word};
      }
    }
  }
  return null;
}
