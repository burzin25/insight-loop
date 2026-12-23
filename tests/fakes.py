"""A scripted stand-in for the OpenAI client, so the loop can be tested without an API key."""

from types import SimpleNamespace as NS


def tool_call(call_id, name, arguments):
    return NS(id=call_id, function=NS(name=name, arguments=arguments))


def reply(tool_calls=None, content=None, finish_reason=None, prompt=10, completion=5):
    reason = finish_reason or ("tool_calls" if tool_calls else "stop")
    message = NS(content=content, tool_calls=tool_calls or None)
    return NS(
        choices=[NS(message=message, finish_reason=reason)],
        usage=NS(prompt_tokens=prompt, completion_tokens=completion),
    )


class FakeClient:
    """Returns the scripted replies in order (repeating the last one if asked to)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []  # a snapshot of `messages` at each call
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, model, messages, tools):
        self.seen.append([dict(m) for m in messages])
        index = min(len(self.seen) - 1, len(self.replies) - 1)
        return self.replies[index]
