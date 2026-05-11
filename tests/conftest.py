import pytest
from tests.fixtures.mock_model import MockModel, MockTokenizer

@pytest.fixture
def mock_model():
    return MockModel()

@pytest.fixture
def mock_tokenizer():
    return MockTokenizer()
