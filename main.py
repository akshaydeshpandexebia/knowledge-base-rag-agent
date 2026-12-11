# -------------------------------------------------
# IMPORT QUESTION ANSWERING FUNCTION
# -------------------------------------------------

# Import ask_question from rag_agent.py.
#
# This function handles retrieval, relevance
# checking, Groq invocation and source extraction.

from rag_agent import ask_question


# -------------------------------------------------
# STEP 1: DISPLAY APPLICATION HEADER
# -------------------------------------------------

def start_application():

    print("\n====================================")

    print("       KNOWLEDGE BASE RAG AGENT")

    print("====================================")

    print("\nAsk questions about your documents.")

    print("Type 'exit' to close the application.")


    # ---------------------------------------------
    # STEP 2: CONTINUOUS USER INTERACTION
    # ---------------------------------------------

    # Keep accepting questions until the user exits.

    while True:

        # Accept question from user.
        question = input("\nYour Question: ").strip()

        # Check exit command.
        if question.lower() in ["exit", "quit"]:

            print("\nExiting Knowledge Base Agent.")

            break

        # Ignore empty input.
        if not question:

            print("Please enter a question.")

            continue

        try:

            # -------------------------------------
            # STEP 3: EXECUTE RAG PIPELINE
            # -------------------------------------

            result = ask_question(question)

            # -------------------------------------
            # STEP 4: DISPLAY ANSWER
            # -------------------------------------

            print("\nAnswer:")

            print(result["answer"])

            # -------------------------------------
            # STEP 5: DISPLAY SOURCE FILES
            # -------------------------------------

            if result["sources"]:

                print("\nSource Documents:")

                for source in result["sources"]:

                    print(f"- {source}")

        except Exception as error:

            # Display an error without terminating
            # the entire application.

            print(
                f"\nAn error occurred: {error}"
            )


# -------------------------------------------------
# STEP 6: APPLICATION ENTRY POINT
# -------------------------------------------------

if __name__ == "__main__":

    start_application()