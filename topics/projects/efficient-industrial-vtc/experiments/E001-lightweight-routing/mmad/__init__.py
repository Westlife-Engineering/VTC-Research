"""Shared, prediction-independent MMAD VQA protocol."""

from string import ascii_uppercase

# MMAD 49db95b39b49acd344c7b915d0b422b09d303102:
# evaluation/examples/GPT4/gpt4v.py:instruction and
# evaluation/examples/Transformers/qwen2_5_vl_query.py:QwenQuery.get_query.
INSTRUCTION = (
    "\nYou are an industrial inspector who checks products by images. "
    "You should judge whether there is a defect in the query image and answer the questions about it."
    "\nAnswer with the option's letter from the given choices directly.\n"
)
ANSWER_INSTRUCTION = "Answer with the option's letter from the given choices directly! "
REFERENCE_INSTRUCTION = (
    "Following is/are 1 image of normal sample, which can be used as a template "
    "to compare the image being queried."
)
QUERY_INSTRUCTION = "Following is the query image: "
QUESTION_INSTRUCTION = "Following is the question list: "

SOURCES = ("MVTec-AD", "MVTec-LOCO", "VisA", "GoodsAD")
TASKS = (
    "Anomaly Detection",
    "Defect Classification",
    "Defect Localization",
    "Defect Description",
    "Defect Analysis",
    "Object Classification",
    "Object Analysis",
)
TASK_ALIASES = {"Object Structure": "Object Analysis", "Object Details": "Object Analysis"}


def normalize_source(source):
    return "MVTec-AD" if source == "DS-MVTec" else source


def format_question(question, options):
    """Render the given question and ordered options for the one-question request."""
    options_text = "".join(f"{letter}. {option}\n" for letter, option in options.items())
    return f"Question: {question} \n{options_text}"


def option_letters(options):
    return ascii_uppercase[: len(options)]


def build_messages(reference, query, prompt):
    """Build one Qwen request using the normal reference before the query image.

    Image arguments may be processor-supported paths or already opened images.
    Apply the chat template with add_generation_prompt=True and add_vision_id=True.
    """
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": INSTRUCTION},
                {"type": "text", "text": ANSWER_INSTRUCTION},
                {"type": "text", "text": REFERENCE_INSTRUCTION},
                {"type": "image", "image": reference},
                {"type": "text", "text": QUERY_INSTRUCTION},
                {"type": "image", "image": query},
                {"type": "text", "text": QUESTION_INSTRUCTION},
                {"type": "text", "text": prompt},
            ],
        }
    ]
