"""Tests for the conversation module."""

from src.common.conversation import (
    Conversation,
    SeparatorStyle,
    conv_templates,
    default_conversation,
)


class TestConversation:
    def test_copy_is_independent(self):
        conv = default_conversation.copy()
        conv.append_message("USER", "hello")
        # Original should not be modified
        assert len(default_conversation.messages) == 0
        assert len(conv.messages) == 1

    def test_get_prompt_single_style(self):
        conv = conv_templates["llava_v0"].copy()
        conv.append_message(conv.roles[0], "What is this?")
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        assert "Human: What is this?" in prompt
        assert prompt.endswith("Assistant:")

    def test_get_prompt_two_style(self):
        conv = conv_templates["llava_v1"].copy()
        conv.append_message(conv.roles[0], "Describe this image.")
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        assert "USER: Describe this image." in prompt
        assert "ASSISTANT:" in prompt

    def test_dict_serialization(self):
        conv = default_conversation.copy()
        conv.append_message("USER", "test message")
        d = conv.dict()
        assert "system" in d
        assert "roles" in d
        assert "messages" in d

    def test_all_templates_exist(self):
        expected = [
            "default", "llava_v0", "llava_v1", "llava_llama_2",
            "mpt", "mistral_instruct", "chatml_direct",
        ]
        for name in expected:
            assert name in conv_templates, f"Missing template: {name}"

    def test_get_images_empty(self):
        conv = default_conversation.copy()
        assert conv.get_images() == []
