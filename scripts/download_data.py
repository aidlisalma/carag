import os
import requests
from tqdm import tqdm

DATA_DIR = "data/raw"

SOURCES = [
    {
        "name": "MITRE ATT&CK",
        "url": "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack-14.1.json",
        "file": "mitre_attack.json",
    },
    {
        "name": "OWASP Top 10 - A01",
        "url": "https://raw.githubusercontent.com/OWASP/Top10/master/2021/docs/en/A01_2021-Broken_Access_Control.md",
        "file": "owasp_A01.md",
    },
    {
        "name": "OWASP Top 10 - A02",
        "url": "https://raw.githubusercontent.com/OWASP/Top10/master/2021/docs/en/A02_2021-Cryptographic_Failures.md",
        "file": "owasp_A02.md",
    },
    {
        "name": "OWASP Top 10 - A03",
        "url": "https://raw.githubusercontent.com/OWASP/Top10/master/2021/docs/en/A03_2021-Injection.md",
        "file": "owasp_A03.md",
    },
    {
        "name": "OWASP Top 10 - A04",
        "url": "https://raw.githubusercontent.com/OWASP/Top10/master/2021/docs/en/A04_2021-Insecure_Design.md",
        "file": "owasp_A04.md",
    },
    {
        "name": "OWASP Top 10 - A05",
        "url": "https://raw.githubusercontent.com/OWASP/Top10/master/2021/docs/en/A05_2021-Security_Misconfiguration.md",
        "file": "owasp_A05.md",
    },
    {
        "name": "OWASP Top 10 - A06",
        "url": "https://raw.githubusercontent.com/OWASP/Top10/master/2021/docs/en/A06_2021-Vulnerable_and_Outdated_Components.md",
        "file": "owasp_A06.md",
    },
    {
        "name": "OWASP Top 10 - A07",
        "url": "https://raw.githubusercontent.com/OWASP/Top10/master/2021/docs/en/A07_2021-Identification_and_Authentication_Failures.md",
        "file": "owasp_A07.md",
    },
    {
        "name": "OWASP Top 10 - A08",
        "url": "https://raw.githubusercontent.com/OWASP/Top10/master/2021/docs/en/A08_2021-Software_and_Data_Integrity_Failures.md",
        "file": "owasp_A08.md",
    },
    {
        "name": "OWASP Top 10 - A09",
        "url": "https://raw.githubusercontent.com/OWASP/Top10/master/2021/docs/en/A09_2021-Security_Logging_and_Monitoring_Failures.md",
        "file": "owasp_A09.md",
    },
    {
        "name": "OWASP Top 10 - A10",
        "url": "https://raw.githubusercontent.com/OWASP/Top10/master/2021/docs/en/A10_2021-Server-Side_Request_Forgery_(SSRF).md",
        "file": "owasp_A10.md",
    },
    {
        "name": "NIST SP 800-53",
        "url": "https://raw.githubusercontent.com/usnistgov/oscal-content/main/nist.gov/SP800-53/rev5/json/NIST_SP-800-53_rev5_catalog.json",
        "file": "nist_800_53.json",
    },
]


def download(source):
    dest = os.path.join(DATA_DIR, source["file"])

    if os.path.exists(dest):
        print(f"  skip: {source['name']} (already downloaded)")
        return

    response = requests.get(source["url"], stream=True, timeout=60)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))

    with open(dest, "wb") as f, tqdm(
        desc=source["name"],
        total=total,
        unit="B",
        unit_scale=True,
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)

    print(f"Downloading {len(SOURCES)} sources to {DATA_DIR}/\n")

    failed = []
    for source in SOURCES:
        try:
            download(source)
        except Exception as e:
            print(f"  failed: {source['name']} — {e}")
            failed.append(source["name"])

    print(f"\nDone. {len(SOURCES) - len(failed)}/{len(SOURCES)} succeeded.")
    if failed:
        print("Failed:", ", ".join(failed))
