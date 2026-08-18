from campus_ai_algorithm.campus_qa.knowledge_loader import normalize_item


def test_normalize_item_supports_metadata_only_eval_delivery():
    item = normalize_item(
        {
            "knowledge_id": "KB_000001",
            "category": "教务学习",
            "canonical_question": "选课系统开放时间是什么时候？",
            "answer": "第 16 周开放。",
            "retrieval_text": "选课系统开放时间",
            "metadata": {
                "source_file": "campus_knowledge_v2_expanded_cleaned.xlsx",
                "source_sheet": "教务学习",
                "source_row_number": 2,
            },
        }
    )

    assert item.source == "campus_knowledge_v2_expanded_cleaned.xlsx#教务学习:2"
    assert item.auto_answer_policy == "test_only"
    assert item.production_usable is False
