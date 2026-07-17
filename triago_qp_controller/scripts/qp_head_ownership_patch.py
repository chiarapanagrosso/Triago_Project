#!/usr/bin/env python3
"""Generate qp_controller.cpp with an exploration head-command ownership gate.

The QP still solves all head/arm variables, but its head publisher is suppressed
while a fresh EXPLORING heartbeat is present on /perception/head_control_owner.
Arm commands and all QP safety calculations remain unchanged.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def _replace_once(text: str, pattern: str, replacement: str, label: str) -> str:
    updated, count = re.subn(pattern, replacement, text, count=1, flags=re.DOTALL)
    if count != 1:
        raise RuntimeError(f"Could not apply {label}: expected one match, found {count}")
    return updated


def patch_qp_source(source: str) -> str:
    source = _replace_once(
        source,
        r'#include <stdexcept>\n',
        '#include <stdexcept>\n#include <atomic>\n#include <chrono>\n#include <cstdint>\n',
        'ownership includes',
    )

    source = _replace_once(
        source,
        r'namespace triago_qp_controller \{\n',
        '''namespace triago_qp_controller {

// Head-command ownership is controlled by a heartbeat rather than a latched
// boolean. If the explorer dies, QP ownership is restored after one second.
namespace {
std::atomic<bool> g_explorer_requests_head{false};
std::atomic<int64_t> g_explorer_heartbeat_ns{0};
rclcpp::Subscription<std_msgs::msg::String>::SharedPtr g_head_owner_subscription;

int64_t steadyNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool explorerOwnsHead() {
    constexpr int64_t kLeaseNs = 1000000000LL;
    const int64_t age = steadyNowNs() - g_explorer_heartbeat_ns.load();
    return g_explorer_requests_head.load() && age >= 0 && age < kLeaseNs;
}
}  // namespace
''',
        'ownership state',
    )

    source = _replace_once(
        source,
        r'(    joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>\(\n        "/joint_states", 10, std::bind\(&QPControllerNode::jointStateCallback, this, std::placeholders::_1\)\);\n)',
        r'''\1
    // The explorer publishes EXPLORING at 20 Hz while it owns the head. QP
    // continues solving, but its head output is suppressed by explorerOwnsHead().
    g_head_owner_subscription = this->create_subscription<std_msgs::msg::String>(
        "/perception/head_control_owner", 10,
        [this](const std_msgs::msg::String::SharedPtr msg) {
            g_explorer_requests_head.store(msg->data == "EXPLORING");
            g_explorer_heartbeat_ns.store(steadyNowNs());
            RCLCPP_DEBUG(this->get_logger(), "Head owner heartbeat: %s", msg->data.c_str());
        });
''',
        'owner subscription',
    )

    # Suppress every QP head publication, including emergency-stop zeros. During
    # exploration, the explorer is the sole TSID head-command producer.
    source, count = re.subn(
        r'(?m)^(\s*)cmd_pub_head->publish\(([^;]+)\);',
        r'\1if (!explorerOwnsHead()) cmd_pub_head->publish(\2);',
        source,
    )
    if count < 3:
        raise RuntimeError(f"Expected at least three head publish sites, found {count}")
    return source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    corrected = patch_qp_source(args.input.read_text(encoding='utf-8'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(corrected, encoding='utf-8')


if __name__ == '__main__':
    main()
