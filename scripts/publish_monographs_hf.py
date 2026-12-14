#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class LocaleSpec:
    code: str
    native_name: str
    english_name: str
    rtl: bool
    role: str


@dataclass(frozen=True)
class MonographSpec:
    slug: str
    title: str
    period: str
    hf_repo: str
    site_path: str
    issue_number: int
    issue_url: str
    summary: str


LOCALES: List[LocaleSpec] = [
    LocaleSpec("en", "English", "English", False, "translation"),
    LocaleSpec("ru", "Русский", "Russian", False, "authoritative"),
    LocaleSpec("zh", "中文", "Simplified Chinese", False, "translation"),
    LocaleSpec("es", "Español", "Spanish", False, "translation"),
    LocaleSpec("fr", "Français", "French", False, "translation"),
    LocaleSpec("ar", "العربية", "Arabic", True, "translation"),
    LocaleSpec("ja", "日本語", "Japanese", False, "monographs_sync"),
    LocaleSpec("id", "Bahasa Indonesia", "Indonesian", False, "monographs_sync"),
    LocaleSpec("sw", "Kiswahili", "Swahili", False, "monographs_sync"),
]

MONOGRAPHS: List[MonographSpec] = [
    MonographSpec(
        slug="evo",
        title="Evolution of Neural Network Architectures, Mathematical Mechanisms and Training Algorithms",
        period="1958-2027",
        hf_repo="goodmai/neural-network-evolution-1958-2027",
        site_path="/monograph/",
        issue_number=816,
        issue_url="https://github.com/goodmai/basalt/issues/816",
        summary=(
            "Chronological monograph from the Mark I perceptron (1958) to sparse hybrid, "
            "full-duplex audio, adaptive runtime (BSL-101..402 / .bslt RFC-001), Qwen4, Gemma 4, "
            "Inkling 2, GigaChat4, Granite Docling V2, and Unlimited-SVG architectures (2026-2027), "
            "paired with Appendix C implementation tracking."
        ),
    ),
    MonographSpec(
        slug="finetune",
        title="Chronological Evolution of Neural Network Fine-Tuning Methods",
        period="2018-2027",
        hf_repo="goodmai/neural-network-finetuning-2018-2027",
        site_path="/monograph/finetune/",
        issue_number=1075,
        issue_url="https://github.com/goodmai/basalt/issues/1075",
        summary=(
            "Taxonomy, mathematical formulations, benchmarks, Appendix B reference listings, "
            "and Appendix C basalt parity covering ULMFiT, LoRA/DoRA/AdaLoRA, PiSSA/OLoRA, "
            "RLHF/DPO/GRPO/DAPO/ORPO/SimPO, Apple Silicon Quantization Pareto (#1214), and .bslt RFC-001 provenance."
        ),
    ),
    MonographSpec(
        slug="additive",
        title="Interpretability of Machine Learning via Feature Interactions and Additive Models",
        period="2006-2027",
        hf_repo="goodmai/additive-models-feature-interactions-2006-2027",
        site_path="/monograph/additive/",
        issue_number=1175,
        issue_url="https://github.com/goodmai/basalt/issues/1175",
        summary=(
            "Analytical monograph uniting post-hoc XAI (SHAP, Faith-SHAP, PolySHAP, OddSHAP, "
            "ProxySHAP, TN-SHAP) and glass-box additive modeling (BasaltAdditive, BasaltAdditiveMLX, "
            "GAMformer, CALM, SARM, SHAP-RM, Auto-Rubric) under Model X-Ray (Glass-Box) / xray (glassbox)."
        ),
    ),
]

SITE_BASE_URL = "https://bas-alt.vercel.app"


def sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_edition_entry(repo_root: Path, mono: MonographSpec, loc: LocaleSpec) -> Dict[str, object]:
    rel_file = f"docs/monograph/{mono.slug}.{loc.code}.md"
    abs_file = repo_root / rel_file
    digest = sha256_file(abs_file)
    present = digest is not None
    site_route = f"{mono.site_path}?lang={loc.code}" if loc.code != "en" else mono.site_path
    return {
        "locale": loc.code,
        "native_name": loc.native_name,
        "english_name": loc.english_name,
        "rtl": loc.rtl,
        "role": loc.role,
        "file": rel_file,
        "present": present,
        "status": "checked_in" if present else "pending_translation",
        "sha256": digest,
        "site_route": site_route,
        "site_url": f"{SITE_BASE_URL}{site_route}",
    }


def render_hf_card(mono: MonographSpec, editions: List[Dict[str, object]]) -> str:
    lang_yaml = "\n".join(f"  - {loc.code}" for loc in LOCALES)
    table_rows = []
    for ed in editions:
        sha = ed["sha256"]
        short_sha = f"`{sha[:12]}`" if isinstance(sha, str) else "`pending`"
        table_rows.append(
            f"| `{ed['locale']}` | {ed['native_name']} | `{ed['file']}` | "
            f"{ed['status']} | {short_sha} | [{ed['site_route']}]({ed['site_url']}) |"
        )
    matrix = "\n".join(table_rows)
    return (
        f"---\n"
        f"license: cc-by-4.0\n"
        f"pretty_name: \"{mono.title} ({mono.period})\"\n"
        f"language:\n"
        f"{lang_yaml}\n"
        f"tags:\n"
        f"  - basalt\n"
        f"  - mlx\n"
        f"  - apple-silicon\n"
        f"  - monograph\n"
        f"  - glass-box\n"
        f"  - xray\n"
        f"---\n\n"
        f"# {mono.title} ({mono.period})\n\n"
        f"**Author:** Aleksei Boklag (Алексей Боклаг) · "
        f"**Repository:** [goodmai/basalt](https://github.com/goodmai/basalt) · "
        f"**Website (`basalt-site`):** [{SITE_BASE_URL}{mono.site_path}]({SITE_BASE_URL}{mono.site_path}) · "
        f"**Problem Book:** [#{mono.issue_number}]({mono.issue_url})\n\n"
        f"{mono.summary}\n\n"
        f"## Terminology Pairing: `Model X-Ray (Glass-Box)` / `xray (glassbox)`\n\n"
        f"Mechanistic inspection (`basalt xray`, MCP `xray` / `glassbox`, `/v1/xray/*`, `/v1/explain/*`) "
        f"and additive glass-box modeling are unified under **`Model X-Ray (Glass-Box)`** (`xray (glassbox)`).\n\n"
        f"## 9-Language Edition Matrix (`en, ru, zh, es, fr, ar, ja, id, sw`)\n\n"
        f"| Code | Language | Source File | Status | SHA-256 (prefix) | `basalt-site` Route |\n"
        f"|---|---|---|---|---|---|\n"
        f"{matrix}\n\n"
        f"## Wave 12–17 Appendix C Highlights\n\n"
        f"- **Adaptive Runtime & Provenance (`BSL-101..402`):** `TensorTopologyScanner`, `ArchitectureIntrospector` (`BSL-401`), "
        f"`UMACapacityPlanner`, `DynamicGraphAssembler`, `AdaptiveKVScheduler`, `basalt explain`, `basalt lock`, and `.bslt` RFC-001.\n"
        f"- **Models & Quantization Parity:** `Qwen4` (MACaQ/MTP/PLE), `Gemma 4`, `Inkling 2` P1–P3, `GigaChat4`, "
        f"`Granite Docling V2`, `Unlimited-SVG`, `Quantization Pareto` (`#1214`), `BasaltAdditive` (`#1203`), and `BasaltAdditiveMLX` (`#1204`).\n\n"
        f"## License\n\n"
        f"Monograph prose: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Appendix B code listings: MIT.\n"
    )


def build_artifacts(repo_root: Path) -> Dict[str, object]:
    site_monographs = []
    hf_cards: Dict[str, str] = {}
    for mono in MONOGRAPHS:
        editions = [build_edition_entry(repo_root, mono, loc) for loc in LOCALES]
        repo_dir = mono.hf_repo.replace("/", "--")
        card_rel = f"huggingface/{repo_dir}/README.md"
        hf_cards[card_rel] = render_hf_card(mono, editions)
        site_monographs.append({
            "slug": mono.slug,
            "title": mono.title,
            "period": mono.period,
            "hf_dataset_repo": mono.hf_repo,
            "site_path": mono.site_path,
            "site_url": f"{SITE_BASE_URL}{mono.site_path}",
            "problem_book_issue": mono.issue_number,
            "problem_book_url": mono.issue_url,
            "appendix_c_waves": "12-17",
            "editions": {ed["locale"]: ed for ed in editions},
        })

    site_manifest = {
        "schema_version": 1,
        "issue": 1215,
        "site_base_url": SITE_BASE_URL,
        "terminology": {
            "primary": "Model X-Ray (Glass-Box)",
            "cli_mcp": "xray (glassbox)",
        },
        "locales": [
            {
                "code": loc.code,
                "native_name": loc.native_name,
                "english_name": loc.english_name,
                "rtl": loc.rtl,
                "role": loc.role,
            }
            for loc in LOCALES
        ],
        "monographs": site_monographs,
    }
    return {"hf_cards": hf_cards, "site_manifest": site_manifest}


def write_outputs(out_dir: Path, artifacts: Dict[str, object]) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    for rel_path, content in sorted(artifacts["hf_cards"].items()):
        dest = out_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        written[rel_path] = sha256_text(content)

    site_rel = "basalt-site/monographs-i18n-manifest.json"
    site_dest = out_dir / site_rel
    site_dest.parent.mkdir(parents=True, exist_ok=True)
    site_json = json.dumps(artifacts["site_manifest"], indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    site_dest.write_text(site_json, encoding="utf-8")
    written[site_rel] = sha256_text(site_json)

    summary = {
        "schema_version": 1,
        "dry_run": True,
        "hf_repos": [m.hf_repo for m in MONOGRAPHS],
        "site_paths": [m.site_path for m in MONOGRAPHS],
        "locales": [loc.code for loc in LOCALES],
        "files": written,
    }
    summary_rel = "publish-manifest.json"
    summary_json = json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    (out_dir / summary_rel).write_text(summary_json, encoding="utf-8")
    return summary


def parse_args(argv: List[str]) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Generate Hugging Face monograph dataset cards and basalt-site 9-language i18n manifest."
    )
    parser.add_argument("--repo-root", type=Path, default=default_root, help="Path to basalt repository root")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for generated artifacts")
    parser.add_argument("--dry-run", action="store_true", help="Write deterministic local artifacts without HF upload")
    parser.add_argument("--json", action="store_true", help="Print deterministic summary JSON to stdout")
    return parser.parse_args(argv)


def main(argv: List[str]) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve()
    artifacts = build_artifacts(repo_root)
    summary = write_outputs(out_dir, artifacts)

    if not args.dry_run:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not token:
            print(
                "Error: live Hugging Face upload requires HF_TOKEN; pass --dry-run to generate local artifacts only.",
                file=sys.stderr,
            )
            return 2

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        print(
            f"Generated {len(summary['files'])} deterministic artifacts for "
            f"{len(summary['hf_repos'])} HF repos and {len(summary['locales'])} locales in {out_dir}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
