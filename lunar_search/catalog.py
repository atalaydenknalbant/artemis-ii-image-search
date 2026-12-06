"""Read active photos from the annotation CSV in the vector index's row order."""
import csv
import hashlib
import re
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv_catalog(annotations, photos):
    """Join the single shared CSV to the published index while preserving vector order."""
    root = Path(annotations).resolve()
    by_id, seen = {}, set()
    with (root / "artemis2_image_annotations.csv").open(encoding="utf-8-sig",newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        for row in reader:
            key = row["image_id"].upper()
            status = row["archive_status"]
            if key in seen or not re.fullmatch(r"ART002E[0-9]{6}",key) or status not in {"active","archived"}:
                raise ValueError(f"Invalid annotation row for {key}")
            seen.add(key)
            if status == "archived":
                continue
            # Group only observed subjects. A transcript speaker, mission target,
            # or body illustrated on a screen does not establish physical visibility.
            bodies = set()
            for field in ("visible_bodies", "source_confirmed_bodies", "reflected_bodies"):
                bodies.update(value for value in row.get(field, "").split(" | ") if value)
            by_id[key] = {
                "id":key,"filename":row["browse_filename"],"url":row["browse_url"],"md5":row["file_md5"].lower(),
                "size":int(row["file_size_bytes"]),"utc":row["capture_utc"],"camera_key":row["camera_key"],
                "camera_serial":row["camera_serial"] or None,"annotation":row["paired_annotation_text"],
                "description":row["visual_description"],
                "crew_members":[name for name in row["crew_members"].split(" | ") if name],
                "visible_bodies":sorted(bodies),
                "tags":[v.removeprefix("visual:") for v in row["visual_tags"].split(" | ") if v],
            }
    result = []
    for photo in photos:
        row = by_id.pop(photo["id"],None)
        if row is None or any(row[f] != photo[f] for f in ("url","md5","annotation","description","tags","utc")):
            raise ValueError(f"The annotation CSV and search index disagree on {photo['id']}")
        row["relative_path"] = photo["relative_path"]
        row["path"] = (root / row["relative_path"]).resolve()
        row["text_sha256"] = hashlib.sha256(row["annotation"].encode()).hexdigest()
        if (not row["path"].is_relative_to(root) or row["path"].name != row["filename"] or row["size"] <= 0
                or not re.fullmatch(r"[0-9a-f]{32}",row["md5"]) or row["text_sha256"] != photo["text_sha256"]):
            raise ValueError(f"Invalid source metadata for {photo['id']}")
        result.append(row)
    if by_id or not result:
        raise ValueError("Active photo IDs in the CSV and the search index differ.")
    return result
