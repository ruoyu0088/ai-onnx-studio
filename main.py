"""Entrypoint for AI ONNX Studio."""

from __future__ import annotations

from ui import AIOnnxStudioApp


def main() -> None:
    AIOnnxStudioApp().run()


if __name__ == "__main__":
    main()
