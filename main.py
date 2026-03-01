# ============================================================
# IMPORTS — bring in all the tools we need
# ============================================================
import os
import sys
import traceback
from io import StringIO
from typing import List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from google import genai
from google.genai import types

# ============================================================
# LOAD ENVIRONMENT VARIABLES (your secret API key)
# ============================================================
load_dotenv()  # This reads your .env file

# ============================================================
# CREATE THE FASTAPI APP
# ============================================================
app = FastAPI()

# CORS = allows other websites/tools to call your API
# Without this, browsers will block the request
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # Allow requests from anywhere
    allow_credentials=True,
    allow_methods=["*"],      # Allow GET, POST, etc.
    allow_headers=["*"],
)

# ============================================================
# DATA MODELS — define what the request and response look like
# ============================================================

# What the user sends TO your endpoint
class CodeRequest(BaseModel):
    code: str  # The Python code as a string

# What your endpoint sends BACK
class CodeResponse(BaseModel):
    error: List[int]   # Line numbers with errors (empty list if no errors)
    result: str        # The actual output or traceback text

# What the AI returns (used internally)
class ErrorAnalysis(BaseModel):
    error_lines: List[int]  # AI's guess at which lines have errors

# ============================================================
# PART 1: TOOL FUNCTION — actually runs the Python code
# ============================================================

def execute_python_code(code: str) -> dict:
    """
    Runs Python code safely and captures its output.
    
    - If the code works: returns {"success": True, "output": "...printed stuff..."}
    - If the code crashes: returns {"success": False, "output": "...error message..."}
    """
    
    # sys.stdout is where print() sends text (your terminal)
    # We're going to temporarily replace it with a fake one
    # so we can CAPTURE what gets printed instead of showing it
    old_stdout = sys.stdout
    sys.stdout = StringIO()  # StringIO = a fake terminal that stores text

    try:
        exec(code)  # Actually run the user's code
        output = sys.stdout.getvalue()  # Grab whatever was printed
        return {"success": True, "output": output}

    except Exception:
        # Something went wrong — grab the full error message
        output = traceback.format_exc()  # Full traceback as a string
        return {"success": False, "output": output}

    finally:
        # ALWAYS restore the real stdout, even if an error happened
        # (the 'finally' block runs no matter what)
        sys.stdout = old_stdout

# ============================================================
# PART 2: AI ERROR ANALYSIS — asks Gemini which line broke
# ============================================================

def analyze_error_with_ai(code: str, traceback_text: str) -> List[int]:
    """
    Sends the code + error message to Gemini AI.
    Gemini reads it like a tutor and says "the error is on line X".
    Returns a list of line numbers, e.g. [3] or [2, 5].
    """
    
    # Connect to Gemini using your API key
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

    # Build the prompt — this is what you "say" to the AI
    prompt = f"""
Analyze this Python code and its error traceback.
Identify the line number(s) where the error occurred.

CODE:
{code}

TRACEBACK:
{traceback_text}

Return the line number(s) where the error is located.
"""

    # Call the Gemini API with structured output
    # "Structured output" means we're forcing the AI to respond
    # in a specific JSON format instead of just rambling text
    response = client.models.generate_content(
        model='gemini-2.0-flash-exp',
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",   # Force JSON response
            response_schema=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "error_lines": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.INTEGER)
                    )
                },
                required=["error_lines"]
            )
        )
    )

    # Parse the AI's JSON response into our ErrorAnalysis model
    # model_validate_json = "take this JSON string and fill in the model fields"
    result = ErrorAnalysis.model_validate_json(response.text)
    return result.error_lines

# ============================================================
# PART 3: THE ACTUAL ENDPOINT — this is what gets called
# ============================================================

@app.post("/code-interpreter", response_model=CodeResponse)
async def code_interpreter(request: CodeRequest):
    """
    Main endpoint. Flow:
    1. Run the code
    2. If success → return output with empty error list
    3. If failure → ask AI for line numbers, return both
    """

    # Step 1: Run the code
    execution_result = execute_python_code(request.code)

    # Step 2: Did it work?
    if execution_result["success"]:
        # ✅ No errors — return the output, empty error list
        return CodeResponse(
            error=[],
            result=execution_result["output"]
        )
    else:
        # ❌ There was an error — ask AI to analyze it
        error_lines = analyze_error_with_ai(
            code=request.code,
            traceback_text=execution_result["output"]
        )

        # Return both the error lines AND the original traceback
        return CodeResponse(
            error=error_lines,
            result=execution_result["output"]
        )