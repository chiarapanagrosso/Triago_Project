"""Standard Gazebo/RViz window tiling.

Layout roles: top-left Gazebo, top-right camera image RViz, bottom row split
main/left-arm/right-arm RViz at 1/2, 1/4, 1/4 width.

Of the two placement mechanisms this originally covered, only Gazebo's is
still applied automatically at launch time: gzclient reads
~/.gazebo/gui.ini's [geometry] section on startup, and write_gazebo_gui_ini()
below seeds it from SAVED_LAYOUT['gazebo']. RViz2 windows also restore their
own top-level 'Window Geometry' X/Y/Width/Height on load, but the launch
files now point -d straight at each .rviz file in triago_qp_controller/rviz/
(the installed share/ copy) rather than at a per-launch patched temp copy --
so RViz window geometry is whatever is baked into that file directly, edited
and saved from an open RViz session (File > Save Config) like any other
display setting, not something these functions write on your behalf.

SAVED_LAYOUT is a snapshot of this tiling as it actually landed on screen on
this device (captured with xwininfo after the window manager applied its own
frame/margins). compute_layout() is the formula it originally came from:
pure fractions of the detected primary-screen resolution, with no allowance
for whatever a given window manager then does to the requested geometry --
kept for re-deriving a fresh layout (e.g. on a different screen), not used
automatically, since its raw output needs the same manual verify-and-freeze
pass that produced SAVED_LAYOUT.
"""
import configparser
import os
import re
import subprocess

DEFAULT_SCREEN_SIZE = (1920, 1080)


SAVED_LAYOUT = {
    'gazebo': (140, 128, 1530, 876),
    'camera': (1670, 50, 1530, 876),
    'rviz_main': (140, 1004, 1530, 996),
    'rviz_left_arm': (1670, 1004, 765, 996),
    'rviz_right_arm': (2435, 1004, 765, 996),
}


def saved_layout():
    """Returns the frozen, verified-on-screen layout (see SAVED_LAYOUT)."""
    return dict(SAVED_LAYOUT)


def detect_primary_screen_size():
    """Best-effort primary-monitor resolution via xrandr; 1920x1080 on failure."""
    try:
        output = subprocess.run(
            ['xrandr', '--current'],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
        match = (
            re.search(r'^\S+ connected primary (\d+)x(\d+)', output, re.MULTILINE)
            or re.search(r'^\S+ connected (\d+)x(\d+)', output, re.MULTILINE)
        )
        if match:
            return int(match.group(1)), int(match.group(2))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return DEFAULT_SCREEN_SIZE


def compute_layout(screen_size=None):
    """Returns {role: (x, y, width, height)} for the standard 5-pane layout."""
    width, height = screen_size or detect_primary_screen_size()
    top_h = height // 2
    bottom_h = height - top_h
    top_left_w = width // 2
    bottom_left_w = width // 2
    bottom_mid_w = width // 4
    # Remainder (not width // 4 again) absorbs odd-width rounding so the three
    # bottom panes always sum exactly to the screen width, leaving no gap.
    bottom_right_w = width - bottom_left_w - bottom_mid_w
    bottom_y = top_h
    return {
        'gazebo': (0, 0, top_left_w, top_h),
        'camera': (top_left_w, 0, width - top_left_w, top_h),
        'rviz_main': (0, bottom_y, bottom_left_w, bottom_h),
        'rviz_left_arm': (bottom_left_w, bottom_y, bottom_mid_w, bottom_h),
        'rviz_right_arm': (bottom_left_w + bottom_mid_w, bottom_y, bottom_right_w, bottom_h),
    }


def write_gazebo_gui_ini(x, y, width, height):
    """Pre-seeds ~/.gazebo/gui.ini so gzclient opens at this geometry.

    Gazebo classic reads this file's [geometry] section at gzclient startup
    (and rewrites it on clean exit), so seeding it before gzclient is spawned
    is enough -- no wmctrl/xdotool post-launch repositioning needed.
    """
    gazebo_dir = os.path.join(os.path.expanduser('~'), '.gazebo')
    gui_ini_path = os.path.join(gazebo_dir, 'gui.ini')
    try:
        os.makedirs(gazebo_dir, exist_ok=True)
        config = configparser.ConfigParser()
        if os.path.exists(gui_ini_path):
            config.read(gui_ini_path)
        if not config.has_section('geometry'):
            config.add_section('geometry')
        config.set('geometry', 'x', str(x))
        config.set('geometry', 'y', str(y))
        config.set('geometry', 'width', str(width))
        config.set('geometry', 'height', str(height))
        with open(gui_ini_path, 'w') as gui_ini_file:
            config.write(gui_ini_file)
    except OSError:
        pass
    return gui_ini_path
