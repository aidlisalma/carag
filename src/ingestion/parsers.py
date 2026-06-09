import json
import os


def _safe_path(path, allowed_dir="data/raw"):
    abs_path = os.path.realpath(path)
    abs_allowed = os.path.realpath(allowed_dir)
    if not abs_path.startswith(abs_allowed):
        raise ValueError(f"Path '{path}' is outside the allowed directory.")
    return abs_path


def parse_mitre(path="data/raw/mitre_attack.json"):
    path = _safe_path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    techniques = []

    for obj in data["objects"]:
        if obj.get("type") != "attack-pattern":
            continue

        external_id = ""
        for ref in obj.get("external_references", []):
            if ref.get("source_name") == "mitre-attack":
                external_id = ref.get("external_id", "")
                break

        tactics = [
            phase["phase_name"]
            for phase in obj.get("kill_chain_phases", [])
            if phase.get("kill_chain_name") == "mitre-attack"
        ]

        name = obj.get("name", "")
        description = obj.get("description", "")
        detection = obj.get("x_mitre_detection", "")
        platforms = obj.get("x_mitre_platforms", [])

        text = f"{name}\n\n{description}"
        if detection:
            text += f"\n\nDetection: {detection}"

        techniques.append({
            "id": external_id,
            "text": text,
            "source": "mitre_attack",
            "metadata": {
                "name": name,
                "tactics": ", ".join(tactics),
                "platforms": ", ".join(platforms),
                "is_subtechnique": obj.get("x_mitre_is_subtechnique", False),
            }
        })

    return techniques


def parse_owasp(data_dir="data/raw"):
    categories = []

    for i in range(1, 11):
        filename = f"owasp_A{i:02d}.md"
        path = os.path.join(data_dir, filename)

        if not os.path.exists(path):
            print(f"  warning: {filename} not found, skipping")
            continue

        with open(_safe_path(path), "r", encoding="utf-8") as f:
            content = f.read()

        category_id = f"A{i:02d}:2021"

        raw_title = content.split("\n")[0].replace("#", "").split("!")[0].strip()
        first_line = raw_title.split("–")[-1].strip()

        categories.append({
            "id": category_id,
            "text": content,
            "source": "owasp",
            "metadata": {
                "name": first_line,
                "category_id": category_id,
            }
        })

    return categories


def parse_nist(path="data/raw/nist_800_53.json"):
    path = _safe_path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    controls = []

    for group in data["catalog"]["groups"]:
        family = group.get("title", "")

        for control in group.get("controls", []):
            control_id = control.get("id", "").upper()
            title = control.get("title", "")

            prose_parts = []
            for part in control.get("parts", []):
                if part.get("prose"):
                    prose_parts.append(part["prose"])
                for subpart in part.get("parts", []):
                    if subpart.get("prose"):
                        prose_parts.append(subpart["prose"])

            text = f"{control_id}: {title}\n\n" + "\n".join(prose_parts)

            controls.append({
                "id": control_id,
                "text": text,
                "source": "nist_800_53",
                "metadata": {
                    "title": title,
                    "family": family,
                }
            })

    return controls
