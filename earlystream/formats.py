"""Format specs. Marker strings are copied from CanIToolCall's family notes and fixtures."""
from .core import Spec, Stream
from .xml import XmlSpec, XmlStream
from .tags import TagSpec, TagStream, GLM, DSML_SPEC

DS_SECTION = ('<｜tool▁calls▁begin｜>', '<｜tool▁calls▁end｜>')
DS_CALL = ('<｜tool▁call▁begin｜>', '<｜tool▁call▁end｜>')
DS_SEP = '<｜tool▁sep｜>'

HERMES = Spec('qwen3-hermes', call_open='<tool_call>', call_close='</tool_call>',
              think_open='<think>', think_close='</think>', body='json')
DEEPSEEK_V31 = Spec('deepseek-v31', call_open=DS_CALL[0], call_close=DS_CALL[1],
                    section_open=DS_SECTION[0], section_close=DS_SECTION[1],
                    think_open='<think>', think_close='</think>', body='name_sep', name_sep=DS_SEP)
DEEPSEEK_V3 = Spec('deepseek-v3', call_open=DS_CALL[0], call_close=DS_CALL[1],
                   section_open=DS_SECTION[0], section_close=DS_SECTION[1],
                   think_open='<think>', think_close='</think>', body='type_sep', name_sep=DS_SEP)
QWEN3_XML = XmlSpec()
LLAMA_JSON = Spec('llama-json', whole_json=True, whole_prefix='<|python_tag|>', keep_ws_before_call=True)


def spec_for(fixture: dict) -> Spec | None:
    fam, tags = fixture['family'], set(fixture['tags'])
    if fam == 'qwen3-hermes':
        return HERMES
    if fam == 'qwen3-xml':
        return QWEN3_XML
    if fam == 'deepseek' and 'x-deepseek-v31' in tags:
        return DEEPSEEK_V31
    if fam == 'deepseek' and 'x-deepseek-v3' in tags:
        return DEEPSEEK_V3
    if fam == 'llama' and 'x-llama-json' in tags:
        return LLAMA_JSON
    if fam == 'glm':
        return GLM
    if fam == 'deepseek' and tags & {'x-deepseek-v32', 'x-deepseek-v4', 'x-deepseek-v41'}:
        return DSML_SPEC
    return None


def make_stream(spec, generation_prompt=None, policy='strict', tools=None, contract='fallback'):
    """contract: how tag formats render typed values. 'fallback' (CanIToolCall): coerce to the declared type, else the
    raw string. 'declared': the value's JSON text, and a value that is not JSON of a declared type makes the call
    malformed; typed values then stream (paper §3.4). JSON-bodied formats have no typed values to render."""
    if isinstance(spec, XmlSpec):
        return XmlStream(spec, generation_prompt, policy, tools, contract)
    if isinstance(spec, TagSpec):
        return TagStream(spec, generation_prompt, policy, tools, contract)
    return Stream(spec, generation_prompt, policy)


def parse_any(spec, text, generation_prompt=None, policy='strict', tools=None, contract='fallback'):
    s = make_stream(spec, generation_prompt, policy, tools, contract)
    s.feed(text)
    s.finish()
    return s.msg
