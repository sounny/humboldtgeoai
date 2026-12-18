#!/usr/bin/env python3
"""
Script to read requirements.txt and install packages via terminal commands.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

_NAME = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_EXTRAS = r"(?:\[\s*" + _NAME + r"(?:\s*,\s*" + _NAME + r")*\s*\])?"
_VERSION_CLAUSE = r"(?:===|==|!=|~=|>=|<=|>|<)\s*[A-Za-z0-9.*+!_-]+"
_SPECIFIER = r"(?:\s*" + _VERSION_CLAUSE + r"(?:\s*,\s*" + _VERSION_CLAUSE + r")*)?"
_MARKER = r"(?:\s*;\s*[A-Za-z0-9_.'\"<>=!~\s(),*+-]+)?"
_REQUIREMENT_RE = re.compile(r"^" + _NAME + _EXTRAS + _SPECIFIER + _MARKER + r"$")


class UnsafeRequirementsPath(ValueError):
    """Raised when a requirements file resolves outside the permitted base directory."""


def is_safe_requirement(line):
    """True for a plain PEP 508 name with optional extras, version specifiers and environment markers.

    Pip options (`-r`, `--index-url`, `-e`), URLs, VCS references, direct `name @ url` references and local
    paths are all refused, so an untrusted requirements file cannot redirect or widen what gets installed.
    """
    return bool(_REQUIREMENT_RE.match(line)) and "@" not in line and "//" not in line


def resolve_requirements_path(file_path, base_dir=None, allow_outside=False):
    """Resolve `file_path` (symlinks and `..` collapsed) and require it to live inside `base_dir`."""
    base = Path(base_dir if base_dir is not None else Path.cwd()).resolve()
    candidate = Path(file_path)
    if not candidate.is_absolute():
        candidate = base / candidate
    resolved = candidate.resolve()
    if not allow_outside and resolved != base and base not in resolved.parents:
        raise UnsafeRequirementsPath(
            f"Refusing to read '{file_path}': it resolves outside '{base}'. "
            "Pass --allow-outside-cwd to read a requirements file elsewhere."
        )
    return resolved


def parse_requirements(file_path="requirements.txt", base_dir=None, allow_outside=False):
    """Return (valid_requirements, rejected) where rejected is a list of (line, reason) tuples."""
    resolved = resolve_requirements_path(file_path, base_dir=base_dir, allow_outside=allow_outside)
    valid, rejected = [], []
    with open(resolved, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#")[0].strip()
            if not line:
                continue
            if is_safe_requirement(line):
                valid.append(line)
            else:
                rejected.append((line, "not a plain package requirement (options, URLs and paths are refused)"))
    return valid, rejected


def read_requirements(file_path="requirements.txt", base_dir=None, allow_outside=False):
    """Read validated requirements from a requirements file; unsafe lines are reported and skipped.

    Path confinement applies only when `base_dir` is given (the command line entry point always gives one).
    """
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found!")
        return []
    valid, rejected = parse_requirements(file_path, base_dir=base_dir, allow_outside=allow_outside or base_dir is None)
    for line, reason in rejected:
        print(f"Rejected requirement {line!r}: {reason}", file=sys.stderr)
    return valid


def install_package(package, method="auto"):
    """Install a single package using pip."""
    if method == "user":
        # Install with --user flag
        cmd = [sys.executable, "-m", "pip", "install", "--user", "--", package]
        method_desc = "with --user flag"
    elif method == "system":
        # Install system-wide (may require --break-system-packages)
        cmd = [sys.executable, "-m", "pip", "install", "--break-system-packages", "--", package]
        method_desc = "system-wide"
    elif method == "normal":
        # Standard pip install (may fail on managed environments)
        cmd = [sys.executable, "-m", "pip", "install", "--", package]
        method_desc = "normally"
    else:  # auto
        # Try --user first, then fallback to --break-system-packages
        return install_package_auto(package)
    
    try:
        print(f"Installing {package} {method_desc}...")
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"✓ Successfully installed {package}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install {package}")
        if e.stderr:
            print(f"Error details: {e.stderr}")
        return False

def install_package_auto(package):
    """Install a single package using pip with automatic fallback."""
    try:
        print(f"Installing {package}...")
        # Try with --user flag first (safer for managed environments)
        subprocess.run([sys.executable, "-m", "pip", "install", "--user", "--", package],
                              capture_output=True, text=True, check=True)
        print(f"✓ Successfully installed {package}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install {package} with --user flag")
        # Try with --break-system-packages as fallback
        try:
            print(f"Trying alternative installation for {package}...")
            subprocess.run([sys.executable, "-m", "pip", "install", "--break-system-packages", "--", package],
                                  capture_output=True, text=True, check=True)
            print(f"✓ Successfully installed {package}")
            return True
        except subprocess.CalledProcessError:
            print(f"✗ Failed to install {package}")
            if e.stderr:
                print(f"Error details: {e.stderr}")
            if e.stdout:
                print(f"Output: {e.stdout}")
            print("Manual installation options:")
            print(f"  pip install --user {package}")
            print(f"  pip install --break-system-packages {package}")
            return False

def install_all_requirements(file_path="requirements.txt", method="auto", base_dir=None, allow_outside=False):
    """Install all validated packages from a requirements file confined to `base_dir` (default: cwd).

    Returns the number of lines that were rejected as unsafe.
    """
    base = base_dir if base_dir is not None else Path.cwd()
    resolved = resolve_requirements_path(file_path, base_dir=base, allow_outside=allow_outside)
    print(f"Reading requirements from {resolved}")
    if not resolved.exists():
        print(f"Error: {file_path} not found!")
        return 0
    requirements, rejected = parse_requirements(resolved, base_dir=base, allow_outside=allow_outside)
    for line, reason in rejected:
        print(f"Rejected requirement {line!r}: {reason}", file=sys.stderr)

    if not requirements:
        print("No requirements found!")
        return len(rejected)

    print(f"Found {len(requirements)} packages to install:")
    for req in requirements:
        print(f"  - {req}")

    print(f"\nStarting installation using method: {method}")

    success_count = 0
    for package in requirements:
        if install_package(package, method):
            success_count += 1

    print(f"\nInstallation complete: {success_count}/{len(requirements)} packages installed successfully")
    return len(rejected)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Install packages from requirements.txt",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Installation methods:
  auto    - Try --user first, fallback to --break-system-packages (default)
  user    - Install with --user flag (user-specific installation)
  system  - Install system-wide with --break-system-packages
  normal  - Standard pip install (may fail on managed environments)

Examples:
  python3 install_requirements.py                    # Auto method
  python3 install_requirements.py --method user      # User installation
  python3 install_requirements.py --method system    # System-wide
  python3 install_requirements.py custom_reqs.txt    # Custom requirements file
        """
    )
    
    parser.add_argument(
        "requirements_file",
        nargs="?",
        default="requirements.txt",
        help="Path to requirements file (default: requirements.txt)"
    )
    
    parser.add_argument(
        "--method",
        choices=["auto", "user", "system", "normal"],
        default="auto",
        help="Installation method (default: auto)"
    )
    
    parser.add_argument(
        "--allow-outside-cwd",
        action="store_true",
        help="Allow reading a requirements file that resolves outside the current directory",
    )

    args = parser.parse_args()

    try:
        rejected = install_all_requirements(args.requirements_file, args.method, allow_outside=args.allow_outside_cwd)
    except UnsafeRequirementsPath as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
    if rejected:
        print(f"Error: {rejected} unsafe requirement line(s) were skipped.", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
