"use strict";

const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("en-US");
const lastPhotoKey = "artemis-image-review:last-image";
let headers;
let columns;
let allRows;
let frames;
let visible;
let position = 0;

// Keep all CSV columns, including quoted commas, escaped quotes and multiline passages.
function parseCsv(text) {
  const records = [];
  const delimiters = /[",\r\n]/g;
  let fields = [];
  let quoted = false;
  let start = text.charCodeAt(0) === 0xfeff ? 1 : 0;

  function endField(end) {
    const raw = text.slice(start, end);
    fields.push(raw.startsWith('"') ? raw.slice(1, -1).replaceAll('""', '"') : raw);
  }

  for (let match; (match = delimiters.exec(text)); ) {
    const char = match[0];
    if (char === '"') {
      if (quoted && text[delimiters.lastIndex] === '"') delimiters.lastIndex++;
      else quoted = !quoted;
      continue;
    }
    if (quoted) continue;
    endField(match.index);
    if (char !== ",") {
      if (char === "\r" && text[delimiters.lastIndex] === "\n") delimiters.lastIndex++;
      if (fields.length > 1 || fields[0] !== "") records.push(fields);
      fields = [];
    }
    start = delimiters.lastIndex;
  }
  if (quoted) throw new Error("An opening quote in the CSV has no closing quote.");
  if (start < text.length || fields.length) {
    endField(text.length);
    records.push(fields);
  }
  return records;
}

function value(row, field) {
  return row[columns[field]] || "";
}

function photoPath(row) {
  let relative = value(row, "archive_path");
  if (!relative) {
    const format = value(row, "image_format") === "image/jpeg" ? "JPEG Images" : "PNG Images";
    const camera = value(row, "source_collection") === "artemis2_crew_camera:browse"
      ? "Nikon crew camera" : "Orion camera";
    relative = [format, camera, value(row, "browse_filename")].join("/");
  }
  return relative.replaceAll("\\", "/").split("/").map(encodeURIComponent).join("/");
}

function addField(list, label, text) {
  const term = document.createElement("dt");
  const description = document.createElement("dd");
  term.textContent = label;
  description.textContent = text;
  list.append(term, description);
}

function showFields() {
  const list = byId("fields");
  list.replaceChildren();
  if (!byId("raw").open || !visible?.length) return;
  const row = visible[position];
  headers.forEach((name, index) => addField(list, name, row[index] || "—"));
}

function showPhoto(row, id) {
  const stage = byId("stage");
  const message = byId("photo-message");
  stage.querySelector("img")?.remove();
  message.textContent = "Opening photo…";
  const image = new Image();
  image.alt = id + ". " + value(row, "visual_description");
  image.decoding = "async";
  const original = byId("original");
  original.textContent = "Open full image";
  original.href = photoPath(row);
  const nasaUrl = value(row, "browse_url");
  const canLoadNasa = nasaUrl.startsWith("https://pds-imaging.jpl.nasa.gov/archive/archive/artemis/artemis2/");
  image.onload = () => {
    if (image.isConnected) message.textContent = "";
  };
  image.onerror = () => {
    if (!image.isConnected) return;
    if (canLoadNasa && image.src !== nasaUrl) {
      message.textContent = "Opening the NASA original…";
      original.href = nasaUrl;
      original.textContent = "Open NASA original";
      image.src = nasaUrl;
      return;
    }
    image.remove();
    message.textContent = "The photo could not be loaded. Its annotation is available here.";
  };
  stage.append(image);
  image.src = original.href;
}

function show(index) {
  if (!visible.length) return;
  position = (index + visible.length) % visible.length;
  const row = visible[position];
  const id = value(row, "image_id").toUpperCase();
  byId("jump-status").textContent = "";
  byId("position").textContent = number.format(position + 1) + " of " + number.format(visible.length);
  byId("previous").disabled = byId("next").disabled = visible.length < 2;
  byId("frame").textContent = id;
  const archived = value(row, "archive_status") === "archived";
  const reason = value(row, "archive_reason").replaceAll("_", " ");
  byId("status").textContent = archived ? ["Archived", reason].filter(Boolean).join(" · ") : "Active";
  byId("camera").textContent = value(row, "camera");
  byId("utc").textContent = value(row, "capture_utc").replace("T", " ").replace(/Z$/, " UTC");
  byId("description").textContent = value(row, "visual_description") || "No visual description recorded.";
  byId("paired").textContent = value(row, "paired_annotation_text") || "No paired text recorded.";
  const tags = value(row, "visual_tags").split(" | ").filter(Boolean);
  byId("tags").replaceChildren(...tags.map((tag) => {
    const chip = document.createElement("li");
    chip.textContent = tag.replace(/^visual:/, "");
    return chip;
  }));
  const crew = value(row, "crew_members").split(" | ").filter(Boolean);
  byId("crew-section").hidden = crew.length === 0;
  byId("crew").textContent = crew.join(", ");
  const context = byId("context");
  context.replaceChildren();
  for (const [name, label] of [
    ["nearest_transcript_context", "Nearby transcript"],
    ["transcript_context_note", "Transcript relationship to this frame"],
    ["recording_identification_note", "Recording evidence"],
    ["report_topic", "Report topic"],
    ["crew_identification_evidence", "Crew identification evidence"],
  ]) {
    const text = value(row, name);
    if (text) addField(context, label, text);
  }
  if (!context.childElementCount) addField(context, "Context", "No source context recorded.");
  showFields();
  showPhoto(row, id);
  const url = new URL(location.href);
  url.searchParams.set("image", id);
  history.replaceState(null, "", url);
  try { localStorage.setItem(lastPhotoKey, id); } catch { /* Browsing works without storage. */ }
}

function setCollection(row) {
  const group = byId("collection").value;
  visible = group === "all" ? allRows : allRows.filter((item) => value(item, "archive_status") === group);
  byId("viewer").hidden = !visible.length;
  byId("jump-status").textContent = visible.length ? "" : "No photos in this collection.";
  show(Math.max(0, visible.indexOf(row)));
}

async function openCollection() {
  const response = await fetch("artemis2_image_annotations.csv", { cache: "no-cache" });
  if (!response.ok) throw new Error("The annotation CSV could not be opened (" + response.status + ").");
  allRows = parseCsv(await response.text());
  headers = allRows.shift();
  columns = Object.fromEntries(headers.map((name, index) => [name, index]));
  const required = ["image_id", "visual_description", "visual_tags", "paired_annotation_text",
    "browse_filename", "archive_status", "archive_path", "image_format", "source_collection"];
  if (!allRows.length || required.some((field) => !(field in columns)) || allRows.some((row) => row.length !== headers.length)) {
    throw new Error("The annotation CSV is empty or has unexpected columns.");
  }
  frames = new Map(allRows.map((row) => [value(row, "image_id").toUpperCase(), row]));
  const requested = new URL(location.href).searchParams.get("image")?.toUpperCase();
  let saved;
  try { saved = localStorage.getItem(lastPhotoKey)?.toUpperCase(); } catch { /* Optional. */ }
  byId("controls").hidden = false;
  byId("loading").hidden = true;
  setCollection(frames.get(requested) || frames.get(saved));
}

byId("previous").onclick = () => show(position - 1);
byId("next").onclick = () => show(position + 1);
byId("raw").ontoggle = showFields;
byId("collection").onchange = () => {
  setCollection(visible[position]);
  byId("collection").blur();
};
byId("jump-form").onsubmit = (event) => {
  event.preventDefault();
  const input = byId("jump");
  const entry = input.value.trim().toUpperCase();
  const id = /^\d{1,6}$/.test(entry) ? "ART002E" + entry.padStart(6, "0") : entry;
  const row = frames.get(id);
  if (!row) {
    byId("jump-status").textContent = "No photo has that image ID.";
    return;
  }
  if (!visible.includes(row)) byId("collection").value = "all";
  setCollection(row);
  input.value = "";
  byId("next").focus({ preventScroll: true });
};
document.addEventListener("keydown", (event) => {
  if (!visible?.length || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
      event.target.closest("input, select, textarea, [contenteditable=true]")) return;
  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
  event.preventDefault();
  show(position + (event.key === "ArrowLeft" ? -1 : 1));
});
openCollection().catch((error) => {
  byId("loading").hidden = false;
  byId("loading").textContent = error.message;
});
