# backend/tests/conftest.py
import os
import sys

# Conclusive Fix: Force single-threading and permit duplicate OpenMP libs 
# BEFORE any other imports happen to prevent macOS Segfaults
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# Optional: Add the backend to the path to ensure imports work during pytest
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))