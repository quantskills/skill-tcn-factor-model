from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.model_factory import SUPPORTED_MODELS
def test_supported_model():
    assert SUPPORTED_MODELS == ('tcn',)
