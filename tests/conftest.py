import sys
from pathlib import Path

# プロジェクト直下を import パスに入れて `from src.physics ...` で読めるようにする
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
