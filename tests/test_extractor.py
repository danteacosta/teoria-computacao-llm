"""Behavioral unit tests for strict text-to-event extraction."""

from __future__ import annotations

import unittest

from automato_llm.extractor import extract_protocol_events


class ProtocolEventExtractorTests(unittest.TestCase):
    def test_extracts_valid_tagged_blocks_in_order_ignoring_blank_lines(self) -> None:
        raw_text = (
            "\n"
            "[INTENT] Classificar risco de migracao de banco de dados.\n"
            "[EVIDENCE] O esquema atual tem 12 chaves estrangeiras ativas.\n"
            "[RISK] Pode haver bloqueio breve durante a alteracao de indice.\n"
            "[DECISION] Executar a migracao em janela de manutencao.\n"
            "[CONFIDENCE] HIGH\n"
            "\n"
        )

        events = extract_protocol_events(raw_text)

        self.assertEqual(
            [event.symbol for event in events],
            ["INTENT", "EVIDENCE", "RISK", "DECISION", "CONFIDENCE"],
        )
        self.assertEqual(events[0].line_number, 2)
        self.assertEqual(events[4].payload, "HIGH")

    def test_returns_empty_tuple_for_blank_or_whitespace_output(self) -> None:
        self.assertEqual(extract_protocol_events("   \n\t\n  "), ())

    def test_maps_untagged_prose_line_to_invalid_event_with_reason(self) -> None:
        raw_text = "Claro! Aqui esta a resposta:\n[INTENT] Responder pergunta."

        events = extract_protocol_events(raw_text)

        self.assertEqual(events[0].symbol, "INVALID")
        self.assertEqual(events[0].line_number, 1)
        self.assertIsNotNone(events[0].extraction_error)
        self.assertEqual(events[1].symbol, "INTENT")

    def test_maps_unknown_tag_to_invalid_event(self) -> None:
        events = extract_protocol_events("[ACTION] Apagar registros antigos.")

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].symbol, "INVALID")
        self.assertIn("ACTION", events[0].extraction_error or "")

    def test_maps_empty_block_payload_to_invalid_event(self) -> None:
        events = extract_protocol_events("[EVIDENCE]    ")

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].symbol, "INVALID")
        self.assertIn("vazio", (events[0].extraction_error or "").lower())

    def test_validates_confidence_level_domain_strictly(self) -> None:
        valid_events = extract_protocol_events("[CONFIDENCE] medium")
        invalid_events = extract_protocol_events("[CONFIDENCE] 95%")

        self.assertEqual(valid_events[0].symbol, "CONFIDENCE")
        self.assertEqual(valid_events[0].payload, "MEDIUM")
        self.assertEqual(invalid_events[0].symbol, "INVALID")
        self.assertIn("LOW", invalid_events[0].extraction_error or "")


if __name__ == "__main__":
    unittest.main()
