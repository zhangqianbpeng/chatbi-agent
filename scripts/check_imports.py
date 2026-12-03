"""检查框架是否可用。由 scripts/install_frameworks.ps1 调用。"""
import importlib.metadata as metadata
import sys

MODULES = [
    ("langchain_core", "langchain-core"),
    ("langchain_openai", "langchain-openai"),
    ("langgraph", "langgraph"),
    ("langsmith", "langsmith"),
    ("llama_index.core", "llama-index-core"),
    ("pydantic", "pydantic"),
]


def main() -> int:
    ok = True
    for mod, dist in MODULES:
        try:
            __import__(mod)
            try:
                ver = metadata.version(dist)
            except metadata.PackageNotFoundError:
                ver = "?"
            print("  OK   %-20s %s" % (dist, ver))
        except ImportError:
            print("  --   %-20s 未安装" % dist)
        except Exception as exc:
            ok = False
            print("  FAIL %-20s %s: %s" % (dist, type(exc).__name__, exc))
    print("ALL OK" if ok else "HAS FAILURE")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
