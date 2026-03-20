import os

# Do not store secrets in source code. Use environment variables instead.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Set this locally with `setx GROQ_API_KEY "<your_key>"` (Windows) or
# `export GROQ_API_KEY="<your_key>"` (macOS/Linux).