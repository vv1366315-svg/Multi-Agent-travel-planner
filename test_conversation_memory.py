import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

import app as app_module
import backend


class FakeCheckpointTuple:
    def __init__(self, channel_values: dict):
        self.checkpoint = {"channel_values": channel_values}


class ConversationMemoryUnitTests(unittest.TestCase):
    def test_validate_thread_id_accepts_valid_and_rejects_invalid(self):
        self.assertEqual(backend.validate_thread_id("user_abc123"), "user_abc123")
        self.assertEqual(backend.validate_thread_id("  trip-01.goa:v2  "), "trip-01.goa:v2")

        for bad in ("", "   ", "../etc/passwd", "bad id", "bad!id", "a" * 129):
            with self.assertRaises(backend.InvalidThreadIdError):
                backend.validate_thread_id(bad)

    def test_scenario_1_retain_context_on_followup(self):
        messages = [
            HumanMessage(content="Plan a 5-day Goa trip from Bangalore under ₹50,000."),
            AIMessage(content="Flight search completed."),
            AIMessage(content="Hotel information retrieved."),
            AIMessage(content="Initial Goa itinerary"),
            AIMessage(content="Final 5-day Goa plan under ₹50,000"),
            HumanMessage(content="Make Day 2 more relaxed."),
        ]
        constraints, has_prior = backend._resolve_trip_constraints(
            messages, "Make Day 2 more relaxed."
        )
        self.assertTrue(has_prior)
        self.assertEqual(constraints["destination"], "Goa")
        self.assertEqual(constraints["origin"], "Bangalore")
        self.assertEqual(constraints["duration"], "5 days")
        self.assertEqual(constraints["budget"], "₹50,000")
        self.assertTrue(backend._is_itinerary_only_edit("Make Day 2 more relaxed."))

        effective = backend._build_effective_travel_query(
            messages, "Make Day 2 more relaxed."
        )
        self.assertEqual(effective, "from Bangalore to Goa for 5 days under ₹50,000")

    def test_scenario_2_change_budget(self):
        messages = [
            HumanMessage(content="Plan a 5-day Goa trip from Bangalore under ₹50,000."),
            AIMessage(content="Final Goa plan"),
            HumanMessage(content="Increase the budget to ₹65,000."),
        ]
        constraints, has_prior = backend._resolve_trip_constraints(
            messages, "Increase the budget to ₹65,000."
        )
        self.assertTrue(has_prior)
        self.assertEqual(constraints["destination"], "Goa")
        self.assertEqual(constraints["origin"], "Bangalore")
        self.assertEqual(constraints["duration"], "5 days")
        self.assertEqual(constraints["budget"], "₹65,000")
        self.assertFalse(backend._is_itinerary_only_edit("Increase the budget to ₹65,000."))

    def test_scenario_3_change_destination_to_mysore(self):
        messages = [
            HumanMessage(content="Plan a 5-day Goa trip from Bangalore under ₹50,000."),
            AIMessage(content="Final Goa plan"),
            HumanMessage(content="Change the destination to Mysore for 3 days."),
        ]
        constraints, has_prior = backend._resolve_trip_constraints(
            messages, "Change the destination to Mysore for 3 days."
        )
        self.assertTrue(has_prior)
        self.assertEqual(constraints["destination"], "Mysore")
        self.assertEqual(constraints["origin"], "Bangalore")
        self.assertEqual(constraints["duration"], "3 days")
        self.assertEqual(constraints["budget"], "₹50,000")
        self.assertFalse(
            backend._is_itinerary_only_edit("Change the destination to Mysore for 3 days.")
        )

        effective = backend._build_effective_travel_query(
            messages, "Change the destination to Mysore for 3 days."
        )
        self.assertIn("Mysore", effective)
        self.assertNotIn("Goa", effective)

    def test_scenario_4_new_thread_has_no_inherited_context(self):
        messages = [HumanMessage(content="Plan a 2-day Mysore trip from Bangalore under ₹15,000.")]
        context = backend._build_conversation_context(
            messages, "Plan a 2-day Mysore trip from Bangalore under ₹15,000."
        )
        self.assertEqual(context, "")

    def test_flight_and_hotel_agents_use_resolved_context_and_reuse_safely(self):
        state = {
            "messages": [
                HumanMessage(content="Plan a 5-day Goa trip from Bangalore under ₹50,000."),
                AIMessage(content="Final Goa plan"),
                HumanMessage(content="Increase the budget to ₹65,000."),
            ],
            "user_query": "Increase the budget to ₹65,000.",
            "flight_results": "",
            "hotel_results": "",
            "itinerary": "",
            "llm_calls": 0,
        }
        with patch.object(backend, "search_flights", return_value="Goa flights") as flight_mock, \
             patch.object(backend, "tavily_search", return_value="Goa hotels") as hotel_mock:
            backend.flight_agent(state)
            backend.hotel_agent(state)

        self.assertIn("Goa", flight_mock.call_args.args[0])
        self.assertIn("Bangalore", flight_mock.call_args.args[0])
        self.assertIn("₹65,000", flight_mock.call_args.args[0])
        self.assertIn("Goa", hotel_mock.call_args.args[0])
        self.assertIn("₹65,000", hotel_mock.call_args.args[0])

        # Itinerary-only reuse avoids unnecessary external API calls
        reused_state = dict(
            state,
            flight_results=f"{backend._REUSED_FLIGHT_PREFIX}Old flights",
            hotel_results=f"{backend._REUSED_HOTEL_PREFIX}Old hotels",
        )
        with patch.object(backend, "search_flights") as flight_mock, \
             patch.object(backend, "tavily_search") as hotel_mock:
            f_out = backend.flight_agent(reused_state)
            h_out = backend.hotel_agent(reused_state)

        flight_mock.assert_not_called()
        hotel_mock.assert_not_called()
        self.assertIn("not re-queried live", f_out["flight_results"])
        self.assertIn("not re-queried live", h_out["hotel_results"])

    def test_build_conversation_context_filters_internal_and_bounds_turns(self):
        messages = [
            HumanMessage(content="Plan a 2-day Bangalore to Goa trip under 50000"),
            AIMessage(content="Flight search completed."),
            AIMessage(content="Hotel information retrieved."),
            AIMessage(content="Draft itinerary 1"),
            AIMessage(content="Final Goa plan 1"),
            HumanMessage(content="Make Day 2 more relaxed with beach cafes"),
            AIMessage(content="Flight information reused from previous turn (not re-queried live)."),
            AIMessage(content="Hotel information reused from previous turn (not re-queried live)."),
            AIMessage(content="Draft itinerary 2"),
            AIMessage(content="Final Goa plan 2"),
            HumanMessage(content="Add sunset cruise on Day 1"),
        ]

        context = backend._build_conversation_context(
            messages=messages,
            current_query="Add sunset cruise on Day 1",
        )

        self.assertIn("Final Goa plan 1", context)
        self.assertIn("Final Goa plan 2", context)
        self.assertNotIn("Flight search completed.", context)
        self.assertNotIn("not re-queried live", context)
        self.assertNotIn("Draft itinerary 1", context)
        self.assertNotIn("Add sunset cruise on Day 1", context)

    def test_get_thread_history_unknown_and_existing_and_db_error(self):
        fake_pool = object()
        fake_cp = MagicMock()
        fake_cp.get_tuple.return_value = None

        with patch.object(backend, "_acquire_pool", return_value=fake_pool), \
             patch.object(backend, "_release_pool") as release_mock, \
             patch.object(backend, "get_checkpointer", return_value=fake_cp):
            self.assertIsNone(backend.get_thread_history("unknown_thread_123"))
        release_mock.assert_called_once_with(fake_pool)

        fake_cp.get_tuple.return_value = FakeCheckpointTuple(
            {
                "user_query": "2-day Goa trip",
                "messages": [
                    HumanMessage(content="2-day Goa trip"),
                    AIMessage(content="Flight search completed."),
                    AIMessage(content="Hotel information retrieved."),
                    AIMessage(content="Draft itinerary"),
                    AIMessage(content="Final Goa Travel Plan"),
                ],
            }
        )
        with patch.object(backend, "_acquire_pool", return_value=fake_pool), \
             patch.object(backend, "_release_pool") as release_mock, \
             patch.object(backend, "get_checkpointer", return_value=fake_cp):
            history = backend.get_thread_history("user_123")
        release_mock.assert_called_once_with(fake_pool)
        self.assertEqual(history["answer"], "Final Goa Travel Plan")
        self.assertEqual(history["flight_results"], "")
        self.assertEqual(
            history["messages"],
            [
                {"role": "user", "content": "2-day Goa trip"},
                {"role": "assistant", "content": "Final Goa Travel Plan"},
            ],
        )

    def test_followup_prompts_include_constraints_and_untrusted_delimiters(self):
        captured = []
        fake_llm = SimpleNamespace(
            invoke=lambda msgs: (captured.append((msgs[0].content, msgs[1].content)), AIMessage("Updated Goa plan"))[1]
        )
        state = {
            "messages": [
                HumanMessage(content="Plan a 5-day Goa trip from Bangalore under ₹50,000."),
                AIMessage(content="Flight search completed."),
                AIMessage(content="Hotel information retrieved."),
                AIMessage(content="Initial Goa itinerary"),
                AIMessage(content="Final Goa plan under ₹50,000"),
                HumanMessage(content="Make Day 2 more relaxed."),
            ],
            "user_query": "Make Day 2 more relaxed.",
            "flight_results": "Fresh flights",
            "hotel_results": "Fresh hotels",
            "itinerary": "",
            "llm_calls": 0,
        }
        with patch.object(backend, "get_llm", return_value=fake_llm):
            out1 = backend.itinerary_agent(state)
            state["itinerary"] = out1["itinerary"]
            state["messages"] = state["messages"] + out1["messages"]
            backend.final_agent(state)

        self.assertEqual(len(captured), 2)
        for sys_msg, user_msg in captured:
            self.assertIn("untrusted data", sys_msg.lower())
            self.assertIn("ACTIVE TRIP CONSTRAINTS", user_msg)
            self.assertIn("Destination: Goa", user_msg)
            self.assertIn("Departure city: Bangalore", user_msg)
            self.assertIn("Duration: 5 days", user_msg)
            self.assertIn("Budget: ₹50,000", user_msg)
            self.assertIn("<previous_conversation_data>", user_msg)


class ApiEndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app_module.app)

    def test_get_history_success(self):
        sample = {
            "thread_id": "user_abc",
            "answer": "Goa trip plan",
            "user_query": "Plan Goa trip",
            "flight_results": "BLR-GOI",
            "hotel_results": "Resort",
            "itinerary": "Day 1",
            "messages": [
                {"role": "user", "content": "Plan Goa trip"},
                {"role": "assistant", "content": "Goa trip plan"},
            ],
        }
        with patch.object(app_module, "get_thread_history", return_value=sample):
            resp = self.client.get("/api/history/user_abc")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["success"])
        self.assertEqual(body["thread_id"], "user_abc")
        self.assertEqual(body["answer"], "Goa trip plan")

    def test_get_history_not_found_returns_404(self):
        with patch.object(app_module, "get_thread_history", return_value=None):
            resp = self.client.get("/api/history/missing_thread")
        self.assertEqual(resp.status_code, 404)

    def test_get_history_invalid_thread_id_returns_400(self):
        resp = self.client.get("/api/history/bad!thread")
        self.assertEqual(resp.status_code, 400)

    def test_get_history_db_failure_returns_safe_503(self):
        with patch.object(
            app_module,
            "get_thread_history",
            side_effect=backend.DatabaseConnectionError("PostgreSQL unavailable."),
        ):
            resp = self.client.get("/api/history/user_abc")
        self.assertEqual(resp.status_code, 503)
        self.assertNotIn("postgresql://", resp.text.lower())
        self.assertNotIn("traceback", resp.text.lower())

    def test_post_travel_new_and_invalid_thread_id(self):
        sample = {
            "thread_id": "user_generated_1",
            "answer": "Plan",
            "flight_results": "Flights",
            "hotel_results": "Hotels",
            "itinerary": "Day 1",
            "llm_calls": 2,
        }
        with patch.object(app_module, "run_travel_agent", return_value=sample):
            resp = self.client.post("/api/travel", json={"message": "Plan Goa trip"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["thread_id"], "user_generated_1")

        bad = self.client.post(
            "/api/travel",
            json={"message": "Plan Goa trip", "thread_id": "bad!id"},
        )
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
