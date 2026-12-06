// Rows refer to the exact photo catalog named in the published manifest.
export function sequenceMembership(index, data) {
  const {photos, manifest} = index;
  if (data.schema !== 1 || data.index_version !== manifest.version ||
      !Array.isArray(data.groups) || !Array.isArray(data.clarity) || data.clarity.length !== photos.length) {
    throw new Error("The exposure sequences belong to a different photo index.");
  }
  const members = new Map();
  for (const rows of data.groups) {
    if (!Array.isArray(rows) || rows.length < 2) throw new Error("Invalid exposure sequence.");
    const frames = [];
    let previous = -Infinity;
    for (const row of rows) {
      const photo = photos[row], clarity = data.clarity[row];
      if (!Number.isInteger(row) || !photo || members.has(photo.id) ||
          !Number.isInteger(clarity) || clarity < 0 || clarity > 20000) throw new Error("Invalid exposure sequence row.");
      const time = Date.parse(photo.utc);
      if (!Number.isFinite(time) || time < previous) throw new Error("Exposure sequence is out of capture order.");
      previous = time;
      frames.push(photo);
      members.set(photo.id, {frames, clarity});
    }
  }
  return members;
}

// A sequence takes the rank of its first admitted match. Clarity chooses between close matches only.
const COVER_SCORE_MARGIN = 0.02;

export function groupMatches(qualified, members, limit=Infinity) {
  const groups = new Map();
  for (const hit of qualified) {
    const member = members.get(hit.photo.id);
    const key = member?.frames ?? hit.photo.id;
    let group = groups.get(key);
    const order = hit.order ?? hit.relevance ?? 0;
    if (!group) {
      if (groups.size >= limit) continue;
      group = {frames: member?.frames ?? [hit.photo], cover: hit, bestOrder: order,
               coverClarity: member?.clarity ?? 0, matches: new Map()};
      groups.set(key, group);
    }
    group.matches.set(hit.photo.id, hit);
    if (member && !group.cover.identifier && Boolean(hit.visualMatch)===Boolean(group.cover.visualMatch) && order >= group.bestOrder - COVER_SCORE_MARGIN &&
        member.clarity > group.coverClarity) {
      group.cover = hit;
      group.coverClarity = member.clarity;
    }
  }
  for (const group of groups.values()) {
    if (group.cover.crewName) group.frames=group.frames.filter(photo=>group.matches.has(photo.id));
  }
  return [...groups.values()];
}
