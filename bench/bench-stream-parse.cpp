// Cost of llama.cpp's streaming tool-call parsing (common_chat_session::feed re-parses the whole output
// per chunk, then the server diffs messages). Feeds one write_file call whose `content` argument is N bytes,
// in 4-byte chunks (about one token), and times feed + compute_diffs per chunk.
#include "chat.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>

static std::string read_file(const std::string & p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }

static std::string payload(size_t n) {  // plausible source text, ASCII, with quotes and newlines
    std::string s; int i = 0;
    while (s.size() < n) s += "def f" + std::to_string(i++) + "(x):\n    return \"value\" + str(x)\n";
    s.resize(n); return s;
}
static std::string json_escape(const std::string & s) {
    std::string o; for (char c : s) { if (c == '"') o += "\\\""; else if (c == '\\') o += "\\\\"; else if (c == '\n') o += "\\n"; else o += c; } return o;
}

int main(int argc, char ** argv) {
    const std::string root = argc > 1 ? argv[1] : ".";
    common_chat_tool tool{"write_file", "Write a file", R"({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]})"};
    common_chat_msg user; user.role = "user"; user.content = "Write the file.";
    struct Fmt { const char * tmpl; bool xml; };
    std::vector<Fmt> fmts = {{"models/templates/Qwen-Qwen2.5-7B-Instruct.jinja", false}, {"models/templates/Qwen3-Coder.jinja", true}};
    std::printf("%-34s %8s %8s %10s %12s %12s %s\n", "template", "bytes", "chunks", "total ms", "last-1% us", "per-chunk-0 us", "args ok");
    for (auto & fm : fmts) {
        auto tmpls = common_chat_templates_ptr(common_chat_templates_init(nullptr, read_file(root + "/" + fm.tmpl)));
        common_chat_templates_inputs in; in.messages = {user}; in.tools = {tool};
        for (size_t n : {1024, 4096, 16384, 65536}) {
            std::string body = payload(n), out;
            if (fm.xml) out = "<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\n" + body + "\n</parameter>\n</function>\n</tool_call>";
            else out = "<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.py\", \"content\": \"" + json_escape(body) + "\"}}\n</tool_call>";
            common_chat_session s(tmpls.get(), nullptr, in);
            common_chat_msg prev = s.msg();
            std::vector<double> us; double total = 0;
            for (size_t i = 0; i < out.size(); i += 4) {
                auto t0 = std::chrono::steady_clock::now();
                common_chat_msg cur = s.feed(common_chat_input(out.substr(i, 4)));
                auto d = common_chat_msg_diff::compute_diffs(prev, cur);
                prev = cur;
                double e = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                us.push_back(e); total += e;
            }
            auto fin = s.finish(common_chat_input(""));
            bool ok = fin.tool_calls.size() == 1 && fin.tool_calls[0].name == "write_file" && fin.tool_calls[0].arguments.find("def f0") != std::string::npos;
            size_t k = std::max<size_t>(1, us.size() / 100); double tail = 0;
            for (size_t j = us.size() - k; j < us.size(); j++) tail += us[j];
            std::printf("%-34s %8zu %8zu %10.1f %12.1f %12.1f %s\n", fm.tmpl + 17, n, us.size(), total / 1e3, tail / k, us[0], ok ? "yes" : "NO");
        }
    }
}
