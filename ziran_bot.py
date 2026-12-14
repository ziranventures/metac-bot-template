"""
Zìrán forecasting bot.

Built on the Metaculus template (FallTemplateBot2026). Changes:
1. Draft -> critique -> revise loop for binary, multiple-choice and numeric
   questions. A separate critic model reviews each draft against the exact
   resolution criteria, base rates, time remaining and overconfidence, and the
   forecaster then writes a revised final answer. The 2026 summer winner
   credited a critic loop as its main edge.
2. Models are pinned through environment variables instead of the library's
   old defaults, so the strongest available models are used.
3. Binary forecasts are clipped to [0.02, 0.98] to cap the cost of rare
   large misses under log scoring.

No human is in the loop: every forecast is produced and posted automatically.
"""

import argparse
import asyncio
import logging
import os
from datetime import datetime
from typing import Literal

import dotenv

from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (  # noqa: E402
    BinaryPrediction,
    BinaryQuestion,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    PredictedOptionList,
    ReasonedPrediction,
    clean_indents,
    structure_output,
)

from main import FallTemplateBot2026  # noqa: E402

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

BINARY_FLOOR, BINARY_CEIL = 0.02, 0.98


def _llm(env_name: str, fallback: str, temperature: float) -> GeneralLlm:
    return GeneralLlm(
        model=os.getenv(env_name, fallback),
        temperature=temperature,
        timeout=180,
        allowed_tries=3,
    )


def ziran_llms() -> dict:
    return {
        "default": _llm(
            "ZIRAN_FORECASTER_MODEL", "openrouter/anthropic/claude-opus-4.8", 0.5
        ),
        "critic": _llm("ZIRAN_CRITIC_MODEL", "openrouter/openai/gpt-5.5", 0.2),
        "researcher": os.getenv("ZIRAN_RESEARCHER", "asknews/news-summaries"),
        "summarizer": _llm(
            "ZIRAN_SUMMARIZER_MODEL", "openrouter/openai/gpt-4.1-mini", 0.2
        ),
        "parser": _llm("ZIRAN_PARSER_MODEL", "openrouter/openai/gpt-4.1-mini", 0.0),
    }


class ZiranBot(FallTemplateBot2026):
    """Template bot plus a critic-revision step on every forecast."""

    _max_concurrent_questions = int(os.getenv("ZIRAN_CONCURRENCY", "2"))
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)

    async def _critique_and_revise(
        self, question: MetaculusQuestion, original_prompt: str, draft: str
    ) -> str:
        critic_prompt = clean_indents(
            f"""
            You are a sceptical reviewer of probabilistic forecasts, scored by log score.
            Today is {datetime.now().strftime("%Y-%m-%d")}.

            The forecaster was given this task:
            <task>
            {original_prompt}
            </task>

            The forecaster's draft:
            <draft>
            {draft}
            </draft>

            Review the draft. Be concrete and brief. Check:
            1. Does it answer exactly what the resolution criteria and fine print say, including dates, thresholds, sources and edge cases? Name any misreading.
            2. Is the time remaining before resolution correctly accounted for? Most things change slowly.
            3. What reference class and base rate apply, and does the draft use them?
            4. Is any claimed fact doubtful, out of date or unsupported by the research?
            5. Is the forecast overconfident or underconfident? For numeric questions, are the tails wide enough?
            End with the direction and rough size of the change you recommend, or "no change".
            Do not give your own final answer in the required output format.
            """
        )
        critique = await self.get_llm("critic", "llm").invoke(critic_prompt)
        logger.info(f"Critique for {question.page_url}:\n{critique}")

        revise_prompt = clean_indents(
            f"""
            {original_prompt}

            ---
            You already wrote this draft:
            <draft>
            {draft}
            </draft>

            A reviewer responded:
            <review>
            {critique}
            </review>

            Weigh the review on its merits; accept points that are right and reject ones that are wrong.
            Then write a short final rationale and your final answer in exactly the output format the task asks for.
            """
        )
        return await self.get_llm("default", "llm").invoke(revise_prompt)

    async def _binary_prompt_to_forecast(
        self, question: BinaryQuestion, prompt: str
    ) -> ReasonedPrediction[float]:
        draft = await self.get_llm("default", "llm").invoke(prompt)
        reasoning = await self._critique_and_revise(question, prompt, draft)
        prediction: BinaryPrediction = await structure_output(
            reasoning,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=clean_indents(
                f"""
                The text gives a probability forecast for a binary question. Use the FINAL answer.
                {self._create_resolved_question_parsing_message()}
                """
            ),
        )
        value = max(BINARY_FLOOR, min(BINARY_CEIL, prediction.prediction_in_decimal))
        logger.info(f"Forecasted {question.page_url}: {value}")
        return ReasonedPrediction(prediction_value=value, reasoning=reasoning)

    async def _multiple_choice_prompt_to_forecast(
        self, question: MultipleChoiceQuestion, prompt: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        draft = await self.get_llm("default", "llm").invoke(prompt)
        reasoning = await self._critique_and_revise(question, prompt, draft)
        options: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=clean_indents(
                f"""
                Use the FINAL probabilities. Option names must be exactly one of: {question.options}
                Remove any "Option" prefix that is not part of the name. Keep options with 0% as entries.
                {self._create_resolved_question_parsing_message()}
                """
            ),
        )
        logger.info(f"Forecasted {question.page_url}: {options}")
        return ReasonedPrediction(prediction_value=options, reasoning=reasoning)

    async def _numeric_prompt_to_forecast(
        self, question: NumericQuestion, prompt: str
    ) -> ReasonedPrediction[NumericDistribution]:
        draft = await self.get_llm("default", "llm").invoke(prompt)
        revised = await self._critique_and_revise(question, prompt, draft)

        return await self._parse_numeric_reasoning(question, revised)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run the Zìrán forecasting bot")
    parser.add_argument(
        "--mode",
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
    )
    parser.add_argument(
        "--no-publish", action="store_true", help="Forecast without posting"
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode

    check_environment(strict=True)
    publish = not args.no_publish
    print_startup_banner(run_mode, will_publish=publish)

    bot = ZiranBot(
        research_reports_per_question=1,
        predictions_per_research_report=int(os.getenv("ZIRAN_SAMPLES", "3")),
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms=ziran_llms(),
    )

    client = MetaculusClient()
    if run_mode == "tournament":
        reports = asyncio.run(
            bot.forecast_on_tournament(
                client.CURRENT_AI_COMPETITION_ID, return_exceptions=True
            )
        ) + asyncio.run(
            bot.forecast_on_tournament(
                client.CURRENT_MINIBENCH_ID, return_exceptions=True
            )
        )
    elif run_mode == "metaculus_cup":
        bot.skip_previously_forecasted_questions = False
        reports = asyncio.run(
            bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    else:
        bot.skip_previously_forecasted_questions = False
        reports = asyncio.run(
            bot.forecast_on_tournament("bot-testing-area", return_exceptions=True)
        )

    bot.log_report_summary(reports)
    print_run_summary_banner(reports, will_publish=publish, tournament_url=None)
