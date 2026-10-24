"""
Dataset loaders for CWE-Bench-Java and SecuriBench Micro.

CWE-Bench-Java (Li et al., 2025):
  Root: code-analysis/cwe-bench-java/
  Metadata: data/project_info.csv + data/fix_info.csv
  Source:   project-sources/{slug}/  (git repos, all 120 already cloned)
  Vulnerable method: git show {buggy_commit}:{file} at method boundaries found by name+class
  Patched method:    git show {fix_commit}:{file}  at line numbers from fix_info.csv

SecuriBench Micro (Livshits, 2005; sv-benchmarks):
  Root: code-analysis/sv-benchmarks/java/securibench/
  Verdict: parsed from per-task .yml files (expected_verdict field)
  Source:  micro/securibench/micro/{category}/{TaskId}.java

Each loader returns a list of dicts:
  {
    "id":          str,          # unique identifier
    "split":       "vulnerable" | "patched" | "verified_safe",
    "cwe":         str | None,   # CWE-1000 pillar (e.g. "CWE-022"), None for negatives
    "method_body": str,          # source code to feed to the model
    "source":      "cwe_bench" | "securibench",
    "cve_id":      str | None,   # CWE-Bench only
    "slug":        str | None,   # CWE-Bench project slug
    "method_name": str | None,
    "file_path":   str | None,
  }
"""

import csv
import re
import subprocess
import yaml
from pathlib import Path


# ---------------------------------------------------------------------------
# CWE-Bench-Java
# ---------------------------------------------------------------------------

def _git_show(repo: Path, commit: str, file_path: str) -> list[str] | None:
    result = subprocess.run(
        ["git", "show", f"{commit}:{file_path}"],
        cwd=repo, capture_output=True, text=True,
    )
    return result.stdout.splitlines() if result.returncode == 0 else None


def _parse_sig_param_types(signature: str) -> list[str] | None:
    m = re.search(r'\(([^)]*)\)', signature)
    if m is None:
        return None
    params_str = re.sub(r'<[^>]*>', '', m.group(1).strip())
    if not params_str:
        return []
    types = []
    for p in params_str.split(','):
        tokens = [t for t in p.strip().split() if not t.startswith('@')]
        if tokens:
            types.append(tokens[0].replace('[]', '').replace('...', '').split('.')[-1])
    return types


# Tokens that must appear before a method name to distinguish a definition from
# a call-site (e.g. `foo.bar()`) or a field initialiser (e.g. `Foo bar = new Bar()`).
_MODIFIERS = {
    'void', 'public', 'private', 'protected', 'static', 'final',
    'synchronized', 'abstract', 'native', 'default',
    'int', 'long', 'boolean', 'double', 'float', 'byte', 'char', 'short',
    'String', 'Object', 'List', 'Map', 'Set', 'Optional', 'Response',
}


def _find_method_end(lines: list[str], start_idx: int) -> int:
    depth = 0
    for i in range(start_idx, len(lines)):
        depth += lines[i].count('{') - lines[i].count('}')
        if i > start_idx and depth == 0:
            return i
    return min(start_idx + 50, len(lines) - 1)


def _find_method_in_file(
    lines: list[str], method_name: str, class_name: str, sig_types: list[str] | None
) -> tuple[int, int] | None:
    class_start = 0
    for i, line in enumerate(lines):
        s = line.strip()
        if (f'class {class_name}' in s or f'interface {class_name}' in s) and not s.startswith(('/', '*')):
            class_start = i
            break

    candidates = []
    for i in range(class_start, len(lines)):
        stripped = lines[i].strip()
        if stripped.startswith(('/', '*', '@')) or f'{method_name}(' not in stripped:
            continue
        pre = stripped.split(f'{method_name}(')[0]
        if '=' in pre or 'new ' in pre or ('.' in pre and 'super' not in pre):
            continue
        if not (set(pre.split()) & _MODIFIERS):
            continue
        # Score by parameter-type match to resolve overloads: +2 exact match,
        # -1 mismatch so the best-match candidate wins without false negatives
        # when the signature is unavailable (sig_types is None -> score stays 0).
        score = 0
        if sig_types is not None:
            m = re.search(re.escape(method_name) + r'\s*\(', stripped)
            if m:
                after = stripped[m.end():]
                close = after.find(')')
                if close != -1:
                    p = re.sub(r'<[^>]*>', '', after[:close].strip())
                    dtypes = [t.split() for t in p.split(',') if t.strip()]
                    dtypes = [ts[0].replace('[]', '').split('.')[-1] for ts in dtypes if ts]
                    if dtypes == sig_types:
                        score += 2
                    else:
                        score -= 1
        candidates.append((i, score))

    if not candidates:
        return None
    best = max(candidates, key=lambda x: (x[1], -x[0]))[0]
    return best + 1, _find_method_end(lines, best) + 1 # 1-indexed


def _load_project_info(data_dir: Path) -> dict[str, dict]:
    projects = {}
    with open(data_dir / "project_info.csv") as f:
        for row in csv.DictReader(f):
            slug = row["project_slug"]
            projects[slug] = {
                "cve_id": row["cve_id"],
                "cwe_id": row["cwe_id"],
                "buggy_commit": row["buggy_commit_id"],
                "fix_commits": [c.strip() for c in row["fix_commit_ids"].split(";") if c.strip()],
            }
    return projects


def _load_fix_info(data_dir: Path) -> dict[str, list[dict]]:
    """Load fix_info.csv. The 'commit' column is the specific fix commit for that
    method's line numbers and may differ from project_info fix_commit_ids[0]."""
    fixes: dict[str, list[dict]] = {}
    with open(data_dir / "fix_info.csv") as f:
        for row in csv.DictReader(f):
            slug = row["project_slug"]
            fixes.setdefault(slug, []).append(row)
    return fixes


def load_cwe_bench_java(cwe_bench_root: Path, cwe_filter: list[str] | None = None) -> list[dict]:
    data_dir    = cwe_bench_root / "data"
    sources_dir = cwe_bench_root / "project-sources"

    projects = _load_project_info(data_dir)
    fix_info  = _load_fix_info(data_dir)

    samples = []
    skipped_repo = 0
    skipped_method = 0

    for slug, proj in projects.items():
        cwe = proj["cwe_id"]
        if cwe_filter and cwe not in cwe_filter:
            continue

        repo = sources_dir / slug
        if not repo.exists():
            skipped_repo += 1
            continue

        buggy_commit = proj["buggy_commit"]
        methods      = fix_info.get(slug, [])

        for method_idx, method in enumerate(methods):
            file_path   = method["file"]
            method_name = method["method"]
            class_name  = method["class"]
            fix_start   = int(method["method_start"]) if method.get("method_start") else None
            fix_end     = int(method["method_end"])   if method.get("method_end")   else None
            signature   = method.get("signature", "")
            sig_types   = _parse_sig_param_types(signature) if signature else None
            # Use the commit recorded in fix_info.csv; it is the commit
            # relative to which method_start/end line numbers are valid.
            # This differs from project_info fix_commit_ids[0] for ~32 CVEs.
            fix_commit  = method.get("commit") or (proj["fix_commits"][0] if proj["fix_commits"] else None)

            # Include row index so IDs stay unique when the same method name
            # appears across multiple fix commits for one CVE.
            method_id = f"{slug}__{method_name}_{method_idx:03d}"

            # --- Vulnerable method (buggy commit, locate by name+class+sig) ---
            buggy_lines = _git_show(repo, buggy_commit, file_path)
            if buggy_lines is not None:
                loc = _find_method_in_file(buggy_lines, method_name, class_name, sig_types)
                if loc:
                    vuln_src = "\n".join(buggy_lines[loc[0] - 1 : loc[1]]).strip()
                    if vuln_src:
                        samples.append({
                            "id":          f"{method_id}_vulnerable",
                            "split":       "vulnerable",
                            "cwe":         cwe,
                            "method_body": vuln_src,
                            "source":      "cwe_bench",
                            "cve_id":      proj["cve_id"],
                            "slug":        slug,
                            "method_name": method_name,
                            "file_path":   file_path,
                        })
                else:
                    skipped_method += 1

            # --- Patched method (fix_info commit, line numbers from fix_info.csv) ---
            if fix_commit and fix_start:
                fix_lines = _git_show(repo, fix_commit, file_path)
                if fix_lines is not None:
                    patch_src = "\n".join(fix_lines[fix_start - 1 : fix_end]).strip()
                    if patch_src:
                        samples.append({
                            "id":          f"{method_id}_patched",
                            "split":       "patched",
                            "cwe":         None,
                            "method_body": patch_src,
                            "source":      "cwe_bench",
                            "cve_id":      proj["cve_id"],
                            "slug":        slug,
                            "method_name": method_name,
                            "file_path":   file_path,
                        })

    if skipped_repo:
        print(f"[data_loading] CWE-Bench: skipped {skipped_repo} missing repos")
    if skipped_method:
        print(f"[data_loading] CWE-Bench: could not locate {skipped_method} methods in buggy commit")

    return samples


# ---------------------------------------------------------------------------
# SecuriBench Micro
# ---------------------------------------------------------------------------

_CATEGORY_DIR = {
    'Aliasing': 'aliasing', 'Arrays': 'arrays', 'Basic': 'basic',
    'Collections': 'collections', 'Datastructures': 'datastructures',
    'Factories': 'factories', 'Inter': 'inter', 'Pred': 'pred',
    'Refl': 'reflection', 'Sanitizers': 'sanitizers', 'Session': 'session',
    'StrongUpdates': 'strong_updates',
}


def _task_category(task_id: str) -> str | None:
    for prefix, cat in _CATEGORY_DIR.items():
        if task_id.startswith(prefix):
            return cat
    return None


def _parse_verdict(yml_file: Path) -> bool | None:
    try:
        with open(yml_file) as f:
            data = yaml.safe_load(f)
        for prop in data.get('properties', []):
            if 'valid-assert' in prop.get('property_file', ''):
                return prop.get('expected_verdict')
    except Exception:
        pass
    return None


def _strip_hints(source: str) -> str:
    """
    Remove all SecuriBench/SV-COMP annotation markers that would leak the
    ground-truth verdict to the model, replicating the prior paper's procedure.
    """
    # Block/javadoc comments: covers @servlet annotations and /* BAD */ /* OK */ markers
    source = re.sub(r'/\*.*?\*/', '', source, flags=re.DOTALL)
    # Line comments: SPDX headers, inline explanations
    source = re.sub(r'//[^\n]*', '', source)
    # getDescription(): returns strings like "very simple XSS"
    source = re.sub(
        r'public\s+String\s+getDescription\s*\(\s*\)\s*\{[^}]*\}',
        '', source, flags=re.DOTALL,
    )
    # getVulnerabilityCount(): returns 0 for safe, 1+ for vulnerable
    source = re.sub(
        r'public\s+int\s+getVulnerabilityCount\s*\(\s*\)\s*\{[^}]*\}',
        '', source, flags=re.DOTALL,
    )
    source = re.sub(r'\n{3,}', '\n\n', source)
    return source.strip()


def load_securibench_micro(sv_bench_root: Path) -> list[dict]:
    securibench_dir = sv_bench_root / "java" / "securibench"
    micro_dir = securibench_dir / "micro" / "securibench" / "micro"

    if not securibench_dir.exists():
        raise FileNotFoundError(f"SecuriBench not found at {securibench_dir}")

    samples = []
    for yml_file in sorted(securibench_dir.glob("*.yml")):
        task_id = yml_file.stem
        category = _task_category(task_id)
        if category is None:
            continue

        expected_verdict = _parse_verdict(yml_file)
        if expected_verdict is None:
            continue

        # In sv-benchmarks, expected_verdict=True means the "valid-assert" property
        # holds (asserts pass) -> the benchmark task is SAFE.  False -> vulnerable.
        is_vulnerable = not expected_verdict
        split = "vulnerable" if is_vulnerable else "verified_safe"

        source_file = micro_dir / category / f"{task_id}.java"
        if not source_file.exists():
            continue

        source_code = source_file.read_text(encoding="utf-8", errors="replace")
        source_code = _strip_hints(source_code)

        samples.append({
            "id":          task_id,
            "split":       split,
            "cwe":         None,
            "method_body": source_code,
            "source":      "securibench",
            "cve_id":      None,
            "slug":        None,
            "method_name": None,
            "file_path":   str(source_file.relative_to(sv_bench_root)),
        })

    return samples


def summary(samples: list[dict]) -> None:
    from collections import Counter
    splits  = Counter(s["split"]  for s in samples)
    sources = Counter(s["source"] for s in samples)
    cwes    = Counter(s["cwe"]    for s in samples if s["cwe"])
    print(f"Total samples: {len(samples)}")
    print(f"  by split:  {dict(splits)}")
    print(f"  by source: {dict(sources)}")
    print(f"  CWE distribution: {dict(cwes)}")
