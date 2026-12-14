# -------------------------------------------------
# IMPORT REQUIRED LIBRARIES
# -------------------------------------------------


# FastAPI:
# Used to create our backend web application.

from fastapi import FastAPI, Request, Form


# HTMLResponse:
# Specifies that our endpoint returns HTML content.

from fastapi.responses import HTMLResponse


# Jinja2Templates:
# Used to load and render HTML templates.

from fastapi.templating import Jinja2Templates


# Path:
# Used to construct the templates folder path.

from pathlib import Path


# Threading:
# Used to open the browser automatically
# after the server starts.

import threading


# Webbrowser:
# Opens our application in the default browser.

import webbrowser


# Uvicorn:
# Runs the FastAPI application.

import uvicorn

# Import Groq exception classes.
import groq

# -------------------------------------------------
# STEP 1: IMPORT EXISTING RAG FUNCTION
# -------------------------------------------------


# IMPORTANT:
# We are reusing ask_question() from rag_agent.py.
#
# This function already handles:
# 1. Question embedding.
# 2. ChromaDB retrieval.
# 3. Relevance checking.
# 4. Groq LLM invocation.
# 5. Answer generation.
# 6. Source filename extraction.

from rag_agent import ask_question


# -------------------------------------------------
# STEP 2: INITIALIZE FASTAPI APPLICATION
# -------------------------------------------------


# Create our FastAPI application instance.
#
# FastAPI will use this object to manage
# incoming HTTP requests.

app = FastAPI(

    title="Knowledge Base RAG Agent",

    description="Document-based Question Answering System",

    version="1.0"

)


# -------------------------------------------------
# STEP 3: CONFIGURE HTML TEMPLATE DIRECTORY
# -------------------------------------------------

# Identify the project root directory.

BASE_DIR = Path(__file__).resolve().parent


# Identify the templates directory.

TEMPLATE_DIR = BASE_DIR / "templates"


# Initialize Jinja2 template engine.
#
# FastAPI will use this object to locate
# and render index.html.

templates = Jinja2Templates(

    directory=str(TEMPLATE_DIR)

)


# -------------------------------------------------
# STEP 4: DEFINE HOMEPAGE ENDPOINT
# -------------------------------------------------


# GET /
#
# This endpoint is executed when the user
# opens the application URL in the browser.
#
# Example:
# http://127.0.0.1:8000/

@app.get("/", response_class=HTMLResponse)

def home(request: Request):

    # Render index.html.
    #
    # request:
    # Required by Jinja2Templates.
    #
    # answer, question, sources and error:
    # Variables passed to our HTML page.
    #
    # Initially, these values are empty because
    # the user has not submitted any question.

    return templates.TemplateResponse(

        request=request,

        name="index.html",

        context={

            "answer": None,

            "question": "",

            "sources": [],  #show sources returned by RAG agent

            "error": None

        }

    )


# -------------------------------------------------
# STEP 5: DEFINE QUESTION SUBMISSION ENDPOINT
# -------------------------------------------------


# POST /ask
#
# This endpoint is executed when the user
# clicks the Ask Question button.
#
# It receives the question from index.html.

@app.post("/ask", response_class=HTMLResponse)

def submit_question(

    request: Request,

    # FastAPI extracts the value from the HTML
    # form field named "question".
    #
    # default="" allows us to handle empty
    # submissions ourselves.

    question: str = Form(default="")

):

    # ---------------------------------------------
    # STEP 5A: VALIDATE USER INPUT
    # ---------------------------------------------


    # Remove unnecessary leading and trailing spaces.

    question = question.strip()


    # If the question is empty, do not call
    # the RAG Agent.

    if not question:

        return templates.TemplateResponse(

            request=request,

            name="index.html",

            context={

                "answer": None,

                "question": "",

                "sources": [],

                "error": "Please enter a question before submitting."

            }

        )


    # ---------------------------------------------
    # STEP 5B: CALL RAG AGENT
    # ---------------------------------------------


    try:

        # Execute the existing RAG function.
        #
        # The question is passed to rag_agent.py.
        #
        # The function returns:
        #
        # {
        #     "answer": "...",
        #     "sources": [...]
        # }

        result = ask_question(question)


        # -----------------------------------------
        # STEP 5C: EXTRACT ANSWER AND SOURCES
        # -----------------------------------------


        answer = result["answer"]

        sources = result["sources"]


        # -----------------------------------------
        # STEP 5D: RETURN RESULT TO HTML PAGE
        # -----------------------------------------


        return templates.TemplateResponse(

            request=request,

            name="index.html",

            context={

                "answer": answer,

                "question": question,

                "sources": sources,

                "error": None

            }

        )


    # ---------------------------------------------
    # STEP 5E: HANDLE ERRORS
    # ---------------------------------------------

    # except Exception as error:
    #     # If something goes wrong during retrieval,
    #     # embedding generation or Groq invocation,
    #     # display a readable message on the page.

    #     print(f"RAG Agent Error: {error}")
    #     return templates.TemplateResponse(
    #         request=request,
    #         name="index.html",
    #         context={
    #             "answer": None,
    #             "question": question,
    #             "sources": [],
    #             "error": (
    #                 "Unable to process your question. "
    #                 "Please check the server logs "
    #                 "and try again."
    #             )
    #         },
    #         status_code=500
    #     )

    # Handle Groq rate limit errors.
    except groq.RateLimitError as error:

        # Print the actual error in the server terminal.
        print(f"Groq Rate Limit Error: {error}")

        # Prepare a user-friendly error message.
        error_message = (
            "Groq API rate limit exceeded. "
            "Please wait a moment and try again."
        )


    # Handle invalid or incorrect Groq API keys.
    except groq.AuthenticationError as error:

        # Print the actual error in the server terminal.
        print(f"Groq Authentication Error: {error}")

        # Prepare a user-friendly error message.
        error_message = (
            "Groq authentication failed. "
            "Please check your GROQ_API_KEY configuration."
        )


    # Handle Groq permission-related errors.
    except groq.PermissionDeniedError as error:

        # Print the actual error in the server terminal.
        print(f"Groq Permission Error: {error}")

        # Prepare a user-friendly error message.
        error_message = (
            "Groq API access denied. "
            "Please check your account permissions."
        )


    # Handle model-not-found errors.
    except groq.NotFoundError as error:

        # Print the actual error in the server terminal.
        print(f"Groq Model Error: {error}")

        # Prepare a user-friendly error message.
        error_message = (
            "The configured Groq model is unavailable or invalid. "
            "Please check GROQ_MODEL in your configuration."
        )


    # Handle invalid requests or model configuration errors.
    except groq.BadRequestError as error:

        # Print the actual error in the server terminal.
        print(f"Groq Bad Request Error: {error}")

        # Prepare a user-friendly error message.
        error_message = (
            "Groq could not process the request. "
            "Please check the model configuration and request."
        )

    # Handle Groq API timeout errors.
    except groq.APITimeoutError as error:

        # Print the actual timeout error in the server terminal.
        print(f"Groq API Timeout Error: {error}")

        # Prepare a user-friendly timeout message.
        error_message = (
            "Groq is taking too long to respond. "
            "Please try again in a moment."
        )

    # Handle network connectivity errors.
    except groq.APIConnectionError as error:

        # Print the actual error in the server terminal.
        print(f"Groq Connection Error: {error}")

        # Prepare a user-friendly error message.
        error_message = (
            "Unable to connect to Groq. "
            "Please check your internet connection and try again."
        )


    # Handle other Groq API errors.
    except groq.APIStatusError as error:

        # Print the actual error in the server terminal.
        print(
            f"Groq API Error: HTTP {error.status_code}: {error}"
        )

        # Prepare a user-friendly error message.
        if error.status_code >= 500:

            error_message = (
                "Groq service is temporarily unavailable. "
                "Please try again later."
            )

        else:

            error_message = (
                "Groq API request failed. "
                "Please check the server logs for details."
            )

    # Handle missing Groq API key configuration.
    except ValueError as error:

        # Print the actual error in the server terminal.
        print(f"Configuration Error: {error}")

        # Display a meaningful message to the user.
        error_message = str(error)

    # Handle any other unexpected application errors.
    except Exception as error:

        # Print the actual error in the server terminal.
        print(f"Unexpected RAG Agent Error: {error}")

        # Prepare a generic fallback message.
        error_message = (
            "An unexpected error occurred while processing your question. "
            "Please check the server logs."
        )


    # Display the appropriate error message in the browser.
        return templates.TemplateResponse(
                request=request,
                name="index.html",
                context={
                    "answer": None,
                    "question": question,
                    "sources": [],
                    "error": (
                        "Unable to process your question. "
                        "Please check the server logs "
                        "and try again."
                    )
                },
                status_code=500
            )


# -------------------------------------------------
# STEP 6: START SERVER AND OPEN BROWSER
# -------------------------------------------------


# This block executes only when app.py is run directly.
#
# It starts Uvicorn and automatically opens
# the application in the default browser.

if __name__ == "__main__":


    # Schedule browser opening shortly after
    # the server startup begins.
    #
    # A separate thread prevents browser opening
    # from blocking the server.

    threading.Timer(

        1.5,    #interval timer

        lambda: webbrowser.open(
            "http://127.0.0.1:8000"
        )

    ).start()


    # Start FastAPI application using Uvicorn.

    uvicorn.run(

        app,

        host="127.0.0.1",

        port=8000,

        reload=False

    )
