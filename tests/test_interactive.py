"""Tests for interactive mode, loop handling, and CLI entry point behavior."""

import sys
import os
import pytest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from unipolicy.main import interactive_loop, main, cmd_chat


class TestInteractiveLoop:
    """Focused tests for interactive_loop and exit behavior."""

    def test_exit_command_stops_loop(self):
        """Entering 'exit' should print goodbye and terminate."""
        inputs = iter(["exit"])
        outputs = []

        interactive_loop(
            vector_store=MagicMock(),
            llm=MagicMock(),
            input_fn=lambda prompt: next(inputs),
            print_fn=outputs.append,
        )

        assert any("Goodbye" in str(out) for out in outputs)

    def test_quit_command_stops_loop(self):
        """Entering 'quit' should print goodbye and terminate."""
        inputs = iter(["quit"])
        outputs = []

        interactive_loop(
            vector_store=MagicMock(),
            llm=MagicMock(),
            input_fn=lambda prompt: next(inputs),
            print_fn=outputs.append,
        )

        assert any("Goodbye" in str(out) for out in outputs)

    def test_q_shorthand_stops_loop(self):
        """Entering 'q' should print goodbye and terminate."""
        inputs = iter(["q"])
        outputs = []

        interactive_loop(
            vector_store=MagicMock(),
            llm=MagicMock(),
            input_fn=lambda prompt: next(inputs),
            print_fn=outputs.append,
        )

        assert any("Goodbye" in str(out) for out in outputs)

    def test_empty_input_is_ignored_and_loops(self):
        """Empty input strings should be ignored until a valid command or exit is given."""
        inputs = iter(["", "   ", "exit"])
        prompts = []
        outputs = []

        def mock_input(prompt):
            prompts.append(prompt)
            return next(inputs)

        interactive_loop(
            vector_store=MagicMock(),
            llm=MagicMock(),
            input_fn=mock_input,
            print_fn=outputs.append,
        )

        # Should prompt 3 times (empty, spaces, exit)
        assert len(prompts) == 3
        assert all(p == "You: " for p in prompts)
        assert any("Goodbye" in str(out) for out in outputs)

    def test_eof_handling(self):
        """EOFError (Ctrl+D) should terminate cleanly with goodbye."""
        def mock_input(prompt):
            raise EOFError()

        outputs = []
        interactive_loop(
            vector_store=MagicMock(),
            llm=MagicMock(),
            input_fn=mock_input,
            print_fn=outputs.append,
        )

        assert any("Goodbye" in str(out) for out in outputs)

    def test_keyboard_interrupt_handling(self):
        """KeyboardInterrupt (Ctrl+C) should terminate cleanly with goodbye."""
        def mock_input(prompt):
            raise KeyboardInterrupt()

        outputs = []
        interactive_loop(
            vector_store=MagicMock(),
            llm=MagicMock(),
            input_fn=mock_input,
            print_fn=outputs.append,
        )

        assert any("Goodbye" in str(out) for out in outputs)

    def test_question_execution_and_sources(self):
        """Entering a question passes it to run_rag_pipeline and displays answer and sources."""
        inputs = iter(["How do I submit travel expenses?", "exit"])
        outputs = []

        mock_vector_store = MagicMock()
        mock_llm = MagicMock()

        mock_rag_result = {
            "answer": "Submit via SAP ESS system within 30 days.",
            "sources": [
                {
                    "title": "Travel Expense Policy",
                    "url": "https://www.uni-kassel.de/travel",
                    "doc_id": "doc-001",
                }
            ],
            "num_sources": 1,
        }

        with patch("unipolicy.main.run_rag_pipeline", return_value=mock_rag_result) as mock_pipeline:
            interactive_loop(
                vector_store=mock_vector_store,
                llm=mock_llm,
                top_k=5,
                input_fn=lambda prompt: next(inputs),
                print_fn=outputs.append,
            )

            mock_pipeline.assert_called_once_with(
                mock_vector_store, mock_llm, "How do I submit travel expenses?", top_k=5
            )

        combined_output = " ".join(str(o) for o in outputs)
        assert "Submit via SAP ESS system within 30 days." in combined_output
        assert "Travel Expense Policy" in combined_output
        assert "https://www.uni-kassel.de/travel" in combined_output

    def test_pipeline_error_handling_continues_loop(self):
        """Exceptions in the RAG pipeline should be caught, reported, and not crash the loop."""
        inputs = iter(["Failing question", "exit"])
        outputs = []

        with patch("unipolicy.main.run_rag_pipeline", side_effect=RuntimeError("Simulated LLM error")):
            interactive_loop(
                vector_store=MagicMock(),
                llm=MagicMock(),
                input_fn=lambda prompt: next(inputs),
                print_fn=outputs.append,
            )

        combined_output = " ".join(str(o) for o in outputs)
        assert "Simulated LLM error" in combined_output
        assert "Goodbye" in combined_output


class TestCliEntryPoints:
    """Tests for CLI arguments, subcommands, and default interactive launch."""

    @patch("unipolicy.main.cmd_chat")
    def test_no_subcommand_defaults_to_interactive(self, mock_cmd_chat):
        """Running without subcommands should immediately launch interactive chat."""
        main([])
        mock_cmd_chat.assert_called_once()

    @patch("unipolicy.main.cmd_chat")
    def test_chat_subcommand_preserved(self, mock_cmd_chat):
        """The 'chat' subcommand must be preserved."""
        main(["chat"])
        mock_cmd_chat.assert_called_once()

    @patch("unipolicy.main.cmd_ask")
    def test_ask_subcommand_preserved(self, mock_cmd_ask):
        """The 'ask' subcommand must be preserved."""
        main(["ask", "What is the policy?"])
        mock_cmd_ask.assert_called_once()

    @patch("unipolicy.main.cmd_status")
    def test_status_subcommand_preserved(self, mock_cmd_status):
        """The 'status' subcommand must be preserved."""
        main(["status"])
        mock_cmd_status.assert_called_once()

    @patch("unipolicy.main.cmd_ask")
    def test_direct_question_without_subcommand(self, mock_cmd_ask):
        """Supplying a question directly (unipolicy 'question') delegates to cmd_ask."""
        main(["How do I apply for Erasmus?"])
        mock_cmd_ask.assert_called_once()
        args = mock_cmd_ask.call_args[0][0]
        assert args.question == "How do I apply for Erasmus?"
