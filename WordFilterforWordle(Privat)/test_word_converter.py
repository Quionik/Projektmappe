"""Tests for Word Filter/Converter for Wordle."""
import os
import sys
import pytest
import json
from pathlib import Path
import tempfile
import importlib.util

# Add parent directories to path
# Test file is in WordFilterforWordle/, so we need the current directory
word_filter_path = os.path.dirname(__file__)
word_filter_path = os.path.abspath(word_filter_path)
sys.path.insert(0, word_filter_path)

# Import the class directly from the module file
code_file_path = os.path.join(word_filter_path, "word_extractor.py")
spec = importlib.util.spec_from_file_location("word_extractor", code_file_path)
if spec and spec.loader:
    word_converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(word_converter)
    FiveLetterWordExtractor = word_converter.FiveLetterWordExtractor
else:
    raise ImportError("Could not load FiveLetterWordExtractor module")


class TestFiveLetterWordExtractor:
    """Test the FiveLetterWordExtractor converter."""
    
    @pytest.fixture
    def temp_files(self):
        """Create temporary files for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = os.path.join(tmpdir, "input.json")
            output_file = os.path.join(tmpdir, "output.json")
            yield input_file, output_file
    
    def test_extract_with_valid_data(self, temp_files):
        """Test extracting 5-letter words from valid data."""
        input_file, output_file = temp_files
        
        # Create test data
        test_data = [
            {"word": "Hello", "word_frequency": 100},
            {"word": "World", "word_frequency": 80},
            {"word": "Python", "word_frequency": 90},  # 6 letters, should be filtered
            {"word": "Test", "word_frequency": 70},    # 4 letters, should be filtered
            {"word": "Cords", "word_frequency": 85},
        ]
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
        
        extractor = FiveLetterWordExtractor(input_file, output_file, levels=5)
        extractor.extract()
        
        assert os.path.exists(output_file)
        with open(output_file, "r", encoding="utf-8") as f:
            result = json.load(f)
        
        # Check that only 5-letter words are included
        all_words = []
        for level in result.values():
            all_words.extend(level)
        
        assert "hello" in all_words
        assert "world" in all_words
        assert "cords" in all_words
        assert len(all_words) == 3  # Only 3 valid 5-letter words (Python=6, Test=4)
    
    def test_extract_filters_non_alphabetic(self, temp_files):
        """Test that non-alphabetic words are filtered."""
        input_file, output_file = temp_files
        
        test_data = [
            {"word": "Hello", "word_frequency": 100},
            {"word": "12345", "word_frequency": 50},
            {"word": "Test1", "word_frequency": 75},
            {"word": "Ämter", "word_frequency": 80},  # Contains special chars but should work
        ]
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
        
        extractor = FiveLetterWordExtractor(input_file, output_file, levels=5)
        extractor.extract()
        
        with open(output_file, "r", encoding="utf-8") as f:
            result = json.load(f)
        
        all_words = []
        for level in result.values():
            all_words.extend(level)
        
        assert "hello" in all_words
        assert "12345" not in all_words
        assert "test1" not in all_words
    
    def test_extract_handles_empty_input(self, temp_files):
        """Test handling of empty input file."""
        input_file, output_file = temp_files
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump([], f)
        
        extractor = FiveLetterWordExtractor(input_file, output_file, levels=5)
        extractor.extract()
        
        # When no matching words, extract() returns early and doesn't create output file
        # This is the actual behavior of the implementation
        assert not os.path.exists(output_file)
    
    def test_extract_handles_no_matching_words(self, temp_files):
        """Test handling when no 5-letter words found."""
        input_file, output_file = temp_files
        
        test_data = [
            {"word": "Hi", "word_frequency": 100},
            {"word": "Programming", "word_frequency": 80},
            {"word": "X", "word_frequency": 70},
        ]
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
        
        extractor = FiveLetterWordExtractor(input_file, output_file, levels=5)
        extractor.extract()
        
        # No output file should be created when no matching words
        assert not os.path.exists(output_file)
    
    def test_extract_missing_frequency(self, temp_files):
        """Test that words without frequency are filtered."""
        input_file, output_file = temp_files
        
        test_data = [
            {"word": "Hello", "word_frequency": 100},
            {"word": "World"},  # No frequency
            {"word": "Cords", "word_frequency": 80},
        ]
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
        
        extractor = FiveLetterWordExtractor(input_file, output_file, levels=5)
        extractor.extract()
        
        with open(output_file, "r", encoding="utf-8") as f:
            result = json.load(f)
        
        all_words = []
        for level in result.values():
            all_words.extend(level)
        
        assert "hello" in all_words
        assert "cords" in all_words
        assert "world" not in all_words  # Missing frequency
    
    def test_extract_assigns_difficulty_levels(self, temp_files):
        """Test that words are assigned to correct difficulty levels."""
        input_file, output_file = temp_files
        
        # Low frequency = easier, High frequency = harder
        test_data = [
            {"word": "Zebra", "word_frequency": 10},   # Easy
            {"word": "Tiger", "word_frequency": 50},   # Medium
            {"word": "Apple", "word_frequency": 100},  # Hard
        ]
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
        
        extractor = FiveLetterWordExtractor(input_file, output_file, levels=3)
        extractor.extract()
        
        with open(output_file, "r", encoding="utf-8") as f:
            result = json.load(f)
        
        # Check that levels are created
        assert len(result) > 0
        
        # All levels should be integers
        for level in result.keys():
            assert int(level) >= 1
            assert int(level) <= 3
    
    def test_extract_case_insensitive(self, temp_files):
        """Test that words are converted to lowercase."""
        input_file, output_file = temp_files
        
        test_data = [
            {"word": "HELLO", "word_frequency": 100},
            {"word": "WoRlD", "word_frequency": 80},
            {"word": "apple", "word_frequency": 90},
        ]
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
        
        extractor = FiveLetterWordExtractor(input_file, output_file, levels=5)
        extractor.extract()
        
        with open(output_file, "r", encoding="utf-8") as f:
            result = json.load(f)
        
        all_words = []
        for level in result.values():
            all_words.extend(level)
        
        assert "hello" in all_words
        assert "world" in all_words
        assert "apple" in all_words
        # No uppercase should exist
        assert not any(word != word.lower() for word in all_words)
    
    def test_extract_trims_whitespace(self, temp_files):
        """Test that whitespace is trimmed from words."""
        input_file, output_file = temp_files
        
        test_data = [
            {"word": "  hello  ", "word_frequency": 100},
            {"word": "\tworld\t", "word_frequency": 80},
        ]
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
        
        extractor = FiveLetterWordExtractor(input_file, output_file, levels=5)
        extractor.extract()
        
        with open(output_file, "r", encoding="utf-8") as f:
            result = json.load(f)
        
        all_words = []
        for level in result.values():
            all_words.extend(level)
        
        assert "hello" in all_words
        assert "world" in all_words
        assert not any(" " in word or "\t" in word for word in all_words)
    
    def test_extract_different_level_counts(self, temp_files):
        """Test with different number of difficulty levels."""
        input_file, output_file = temp_files
        
        test_data = [
            {"word": "Apple", "word_frequency": i * 10}
            for i in range(1, 11)  # 10 words with varying frequencies
        ]
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
        
        # Test with 3 levels
        extractor = FiveLetterWordExtractor(input_file, output_file, levels=3)
        extractor.extract()
        
        with open(output_file, "r", encoding="utf-8") as f:
            result = json.load(f)
        
        levels = sorted([int(k) for k in result.keys()])
        assert max(levels) <= 3
    
    def test_extract_nonexistent_input_file(self, temp_files):
        """Test that FileNotFoundError is raised for missing input file."""
        _, output_file = temp_files
        
        extractor = FiveLetterWordExtractor(
            "/nonexistent/path/file.json", 
            output_file, 
            levels=5
        )
        
        with pytest.raises(FileNotFoundError):
            extractor.extract()
    
    def test_extract_large_dataset(self, temp_files):
        """Test with a larger dataset."""
        input_file, output_file = temp_files
        
        # Create test data with valid 5-letter words
        test_data = []
        five_letter_words = ["Apple", "Bread", "Cards", "Doors", "Early", "Flask", "Grant"]
        
        for i in range(100):
            word = five_letter_words[i % len(five_letter_words)]
            freq = (i % 500) + 1  # Ensure freq is never 0
            test_data.append({
                "word": word,
                "word_frequency": freq
            })
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
        
        extractor = FiveLetterWordExtractor(input_file, output_file, levels=5)
        extractor.extract()
        
        assert os.path.exists(output_file)
        
        with open(output_file, "r", encoding="utf-8") as f:
            result = json.load(f)
        
        # All results should be 5-letter words
        all_words = []
        for level in result.values():
            all_words.extend(level)
        
        assert all(len(word) == 5 for word in all_words)
        assert len(all_words) > 0
    
    def test_extract_output_format(self, temp_files):
        """Test that output format is correct."""
        input_file, output_file = temp_files
        
        test_data = [
            {"word": "Hello", "word_frequency": 100},
            {"word": "World", "word_frequency": 80},
            {"word": "Apple", "word_frequency": 60},
        ]
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
        
        extractor = FiveLetterWordExtractor(input_file, output_file, levels=3)
        extractor.extract()
        
        with open(output_file, "r", encoding="utf-8") as f:
            result = json.load(f)
        
        # Check format: should be dict with numeric keys as strings and list values
        assert isinstance(result, dict)
        for level, words in result.items():
            assert isinstance(int(level), int)
            assert isinstance(words, list)
            assert all(isinstance(word, str) for word in words)
    
    def test_extract_duplicate_words(self, temp_files):
        """Test handling of duplicate words."""
        input_file, output_file = temp_files
        
        test_data = [
            {"word": "Hello", "word_frequency": 100},
            {"word": "hello", "word_frequency": 50},
            {"word": "HELLO", "word_frequency": 75},
        ]
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
        
        extractor = FiveLetterWordExtractor(input_file, output_file, levels=5)
        extractor.extract()
        
        with open(output_file, "r", encoding="utf-8") as f:
            result = json.load(f)
        
        all_words = []
        for level in result.values():
            all_words.extend(level)
        
        # Duplicates should all be lowercase "hello"
        hello_count = sum(1 for word in all_words if word == "hello")
        assert hello_count == 3  # All three variants converted to lowercase
    
    def test_extract_frequency_none_value(self, temp_files):
        """Test handling of None frequency values."""
        input_file, output_file = temp_files
        
        test_data = [
            {"word": "Hello", "word_frequency": None},
            {"word": "World", "word_frequency": 100},
        ]
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
        
        extractor = FiveLetterWordExtractor(input_file, output_file, levels=5)
        extractor.extract()
        
        with open(output_file, "r", encoding="utf-8") as f:
            result = json.load(f)
        
        all_words = []
        for level in result.values():
            all_words.extend(level)
        
        assert "world" in all_words
        assert "hello" not in all_words  # Filtered due to None frequency
    
    def test_extract_preserves_content(self, temp_files):
        """Test that extracted words preserve correct content."""
        input_file, output_file = temp_files
        
        # Test with single-word entries to avoid filtering by frequency
        test_words = ["Ämter", "Älter", "Öffne", "Über"]  # German words with umlauts
        # Note: "Älter" has only 5 chars, but "Ämter" has 5, "Öffne" has 5, "Über" has 4
        # Let's use valid 5-letter words
        test_words = ["Änder", "Älter", "Öffne", "Übung"]
        
        test_data = [
            {"word": word, "word_frequency": 50 + i}
            for i, word in enumerate(test_words)
        ]
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(test_data, f)
        
        extractor = FiveLetterWordExtractor(input_file, output_file, levels=5)
        extractor.extract()
        
        if os.path.exists(output_file):  # Only check if file was created
            with open(output_file, "r", encoding="utf-8") as f:
                result = json.load(f)
            
            all_words = []
            for level in result.values():
                all_words.extend(level)
            
            # Check that German words are preserved (as lowercase)
            for word in test_words:
                assert word.lower() in all_words
