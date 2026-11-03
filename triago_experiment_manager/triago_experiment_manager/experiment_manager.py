"""Tk GUI for reproducible TRIAGo user-study sessions and rosbag recording."""
from __future__ import annotations
from datetime import datetime
import json
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any
from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
import yaml
from triago_experiment_manager.bag_manager import BagManager
from triago_experiment_manager.condition_scheduler import build_randomized_schedule, parse_condition_specs
from triago_experiment_manager.launch_command import (
    build_sim_launch_command,
    build_teleop_launch_command,
)
from triago_experiment_manager.metadata_manager import MetadataManager, now_iso
from triago_experiment_manager.system_snapshot import SnapshotJob, start_snapshot_async
from triago_teleop_arms.condition_mapping import resolve_condition, uses_blending, uses_guidance


class ExperimentEventNode(Node):
    def __init__(self) -> None:
        super().__init__('triago_experiment_manager')
        self.publisher = self.create_publisher(String, '/experiment/events', 10)

    def publish_event(self, event: dict[str, Any]) -> dict[str, Any]:
        enriched = dict(event)
        enriched['ros_time_ns'] = self.get_clock().now().nanoseconds
        enriched['wall_time'] = now_iso()
        message = String()
        message.data = json.dumps(enriched, sort_keys=True)
        self.publisher.publish(message)
        return enriched

    def available_topics(self) -> set[str]:
        return {name for name, _types in self.get_topic_names_and_types()}


class ExperimentApp:
    # The reproducibility snapshot of the running trial (see _start_snapshot) and
    # the "recorder has subscribed" announcement still pending for it.
    _snapshot_job: SnapshotJob | None = None
    _snapshot_error_reported = True
    _recording_ready_pending = False
    _recording_requested_monotonic = 0.0

    def __init__(self, root: tk.Tk, node: ExperimentEventNode) -> None:
        self.root = root
        self.node = node
        self.root.title('TRIAGo Experiment Session Manager')
        self.root.geometry('1380x940')
        share = Path(get_package_share_directory('triago_experiment_manager'))
        self.study_config_path = share / 'config' / 'study_config.yaml'
        self.topics_config_path = share / 'config' / 'experiment_topics.yaml'
        self.study_config = self._load_yaml(self.study_config_path)
        self.topics_config = self._load_yaml(self.topics_config_path)
        self.conditions = parse_condition_specs(self.study_config['conditions'])
        study = self.study_config['study']
        participant_cfg = self.study_config['participant']
        rating_cfg = self.study_config['post_trial_ratings']

        self.participant_id = tk.StringVar(value='')
        self.age = tk.StringVar()
        self.handedness = tk.StringVar(value=participant_cfg['handedness_options'][0])
        self.robotics_experience = tk.StringVar(value=participant_cfg['experience_options'][0])
        self.haptics_experience = tk.StringVar(value=participant_cfg['experience_options'][0])
        self.participant_notes = tk.StringVar()
        self.output_root = tk.StringVar(value=str(Path(study['default_output_root']).expanduser()))
        self.repository_path = tk.StringVar(value=str(Path.cwd()))
        self.environment = tk.StringVar(value=study['default_environment'])
        self.world = tk.StringVar(value=study['default_world'])
        self.task = tk.StringVar(value=study['default_task'])
        self.recording_profile = tk.StringVar(value=study['default_recording_profile'])
        self.repetitions = tk.IntVar(value=int(self.study_config['randomization']['default_repetitions']))
        fixed_seed = self.study_config['randomization'].get('fixed_seed')
        self.seed = tk.StringVar(value='' if fixed_seed is None else str(fixed_seed))
        self.rating_vars: dict[str, tk.IntVar] = {
            item['key']: tk.IntVar(value=int(rating_cfg['default']))
            for item in rating_cfg['categories']
        }
        self.trial_notes = tk.StringVar()
        self.status_text = tk.StringVar(value='Create a session to generate the randomized trial order.')
        self.health_text = tk.StringVar(value='ROS graph not checked yet.')
        self.current_trial_text = tk.StringVar(value='No active session')
        self.launch_command = tk.StringVar(value='')
        self.sim_launch_command = tk.StringVar(value='')
        self.practice_mode = False
        self.practice_button: ttk.Button | None = None
        self.elapsed_text = tk.StringVar(value='00:00.0')

        self.metadata: MetadataManager | None = None
        self.session: dict[str, Any] | None = None
        self.schedule: list[dict[str, Any]] = []
        self.current_index = 0
        self.current_trial: dict[str, Any] | None = None
        self.current_trial_dir: Path | None = None
        self.events_path: Path | None = None
        self.started_monotonic: float | None = None
        self.bag_manager = BagManager()
        self.ranking_saved = False

        self._build_ui()
        self._populate_ranking()
        self._refresh_matriculus_preview()
        self._update_trial_preview()
        self._refresh_health()
        self.root.after(1000, self._tick)
        self.root.protocol('WM_DELETE_WINDOW', self._on_close)

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        with path.open('r', encoding='utf-8') as stream:
            return yaml.safe_load(stream) or {}

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)
        outer.columnconfigure(0, weight=1)
        outer.columnconfigure(1, weight=2)
        outer.rowconfigure(1, weight=1)

        participant = ttk.LabelFrame(outer, text='Participant', padding=8)
        participant.grid(row=0, column=0, sticky='nsew', padx=(0, 6), pady=(0, 6))
        ttk.Label(participant, text='Matriculus (automatic)').grid(row=0, column=0, sticky='w', padx=4, pady=3)
        ttk.Entry(participant, textvariable=self.participant_id, state='readonly', width=32).grid(row=0, column=1, sticky='ew', padx=4, pady=3)
        ttk.Button(participant, text='Refresh', command=self._refresh_matriculus_preview).grid(row=0, column=2, padx=4, pady=3)
        self._entry(participant, 1, 'Age', self.age)
        self._combo(participant, 2, 'Teleoperation arm', self.handedness, tuple(self.study_config['participant']['handedness_options']))
        experience_values = tuple(self.study_config['participant']['experience_options'])
        self._combo(participant, 3, 'Robotics experience', self.robotics_experience, experience_values)
        self._combo(participant, 4, 'Haptics experience', self.haptics_experience, experience_values)
        self._entry(participant, 5, 'Notes', self.participant_notes)

        session = ttk.LabelFrame(outer, text='Session and recording', padding=8)
        session.grid(row=0, column=1, sticky='nsew', pady=(0, 6))
        self._directory_entry(session, 0, 'Dataset root', self.output_root, self._refresh_matriculus_preview)
        self._directory_entry(session, 1, 'Repository path', self.repository_path)
        self._combo(session, 2, 'Environment', self.environment, ('simulation', 'robot'))
        # World, task and the sequence seed are not shown: the study design fixes
        # them (per trial / base_seed), and the variables below still carry them.
        self._combo(session, 3, 'Recording profile', self.recording_profile, tuple(self.topics_config['profiles'].keys()))
        ttk.Label(session, text='Repetitions').grid(row=4, column=0, sticky='w', padx=4, pady=3)
        ttk.Spinbox(session, from_=1, to=50, textvariable=self.repetitions, width=8).grid(row=4, column=1, sticky='w', padx=4, pady=3)
        ttk.Button(session, text='Create Session + Randomize Order', command=self._create_session).grid(row=5, column=0, columnspan=3, sticky='ew', padx=4, pady=(8, 3))

        schedule_frame = ttk.LabelFrame(outer, text='Randomized presentation order', padding=8)
        schedule_frame.grid(row=1, column=0, sticky='nsew', padx=(0, 6))
        schedule_frame.rowconfigure(0, weight=1)
        schedule_frame.columnconfigure(0, weight=1)
        self.schedule_tree = ttk.Treeview(schedule_frame, columns=('n', 'label', 'block', 'status'), show='headings', height=18)
        for column, title, width in (('n', '#', 40), ('label', 'Condition', 155), ('block', 'World', 95), ('status', 'Status', 90)):
            self.schedule_tree.heading(column, text=title)
            self.schedule_tree.column(column, width=width, anchor='center')
        self.schedule_tree.grid(row=0, column=0, sticky='nsew')
        scrollbar = ttk.Scrollbar(schedule_frame, orient='vertical', command=self.schedule_tree.yview)
        scrollbar.grid(row=0, column=1, sticky='ns')
        self.schedule_tree.configure(yscrollcommand=scrollbar.set)

        control = ttk.LabelFrame(outer, text='Current trial', padding=10)
        control.grid(row=1, column=1, sticky='nsew')
        control.columnconfigure(1, weight=1)
        ttk.Label(control, textvariable=self.current_trial_text, font=('TkDefaultFont', 14, 'bold')).grid(row=0, column=0, columnspan=5, sticky='w', pady=(0, 8))
        ttk.Label(control, text='Elapsed:').grid(row=1, column=0, sticky='w')
        ttk.Label(control, textvariable=self.elapsed_text, font=('TkDefaultFont', 12, 'bold')).grid(row=1, column=1, sticky='w')
        self.practice_button = ttk.Button(control, text='Practice commands (not recorded)', command=self._toggle_practice_mode)
        self.practice_button.grid(row=1, column=3, columnspan=2, sticky='e')
        ttk.Label(control, text='1. Simulation launch command (restart when the world changes):').grid(row=2, column=0, columnspan=5, sticky='w', pady=(8, 2))
        ttk.Entry(control, textvariable=self.sim_launch_command, state='readonly').grid(row=3, column=0, columnspan=4, sticky='ew')
        ttk.Button(control, text='Copy', command=self._copy_sim_launch_command).grid(row=3, column=4, sticky='ew', padx=(6, 0))
        ttk.Label(control, text='2. Teleop launch command:').grid(row=4, column=0, columnspan=5, sticky='w', pady=(8, 2))
        ttk.Entry(control, textvariable=self.launch_command, state='readonly').grid(row=5, column=0, columnspan=4, sticky='ew')
        ttk.Button(control, text='Copy', command=self._copy_launch_command).grid(row=5, column=4, sticky='ew', padx=(6, 0))

        button_row = ttk.Frame(control)
        button_row.grid(row=6, column=0, columnspan=5, sticky='ew', pady=10)
        self.start_button = ttk.Button(button_row, text='Start Trial', command=self._start_trial, state='disabled')
        self.start_button.pack(side=tk.LEFT, padx=3)
        self.success_button = ttk.Button(button_row, text='Finish: Success', command=lambda: self._finish_trial('success'), state='disabled')
        self.success_button.pack(side=tk.LEFT, padx=3)
        self.failure_button = ttk.Button(button_row, text='Finish: Failure', command=lambda: self._finish_trial('failure'), state='disabled')
        self.failure_button.pack(side=tk.LEFT, padx=3)
        self.abort_button = ttk.Button(button_row, text='Abort Trial', command=lambda: self._finish_trial('aborted'), state='disabled')
        self.abort_button.pack(side=tk.LEFT, padx=3)
        self.note_button = ttk.Button(button_row, text='Add Event / Note', command=self._add_note, state='disabled')
        self.note_button.pack(side=tk.LEFT, padx=3)

        ratings = ttk.LabelFrame(control, text='Post-trial ratings (1–100)', padding=6)
        ratings.grid(row=7, column=0, columnspan=5, sticky='ew', pady=(4, 8))
        ratings.columnconfigure(1, weight=1)
        rating_cfg = self.study_config['post_trial_ratings']
        for row, item in enumerate(rating_cfg['categories']):
            ttk.Label(ratings, text=item['label']).grid(row=row, column=0, sticky='w', padx=4)
            scale = tk.Scale(
                ratings,
                from_=int(rating_cfg['minimum']),
                to=int(rating_cfg['maximum']),
                orient=tk.HORIZONTAL,
                resolution=1,
                variable=self.rating_vars[item['key']],
                showvalue=True,
                length=520,
            )
            scale.grid(row=row, column=1, sticky='ew', padx=4)
        self._entry(ratings, len(rating_cfg['categories']), 'Trial notes', self.trial_notes)

        health = ttk.LabelFrame(control, text='Preflight / status', padding=6)
        health.grid(row=8, column=0, columnspan=5, sticky='nsew')
        health.columnconfigure(0, weight=1)
        ttk.Label(health, textvariable=self.health_text, justify='left').grid(row=0, column=0, sticky='w')
        ttk.Button(health, text='Refresh ROS Health', command=self._refresh_health).grid(row=0, column=1, sticky='e', padx=5)
        ttk.Label(health, textvariable=self.status_text, wraplength=760, justify='left').grid(row=1, column=0, columnspan=2, sticky='w', pady=(8, 0))

        ranking = ttk.LabelFrame(outer, text=self.study_config['session_ranking']['title'], padding=8)
        ranking.grid(row=2, column=0, columnspan=2, sticky='ew', pady=(8, 0))
        ranking.columnconfigure(0, weight=1)
        ttk.Label(ranking, text='Best / most preferred at the top. This ranking is independent from randomized presentation order.').grid(row=0, column=0, columnspan=5, sticky='w', pady=(0, 4))
        self.ranking_list = tk.Listbox(ranking, height=6, exportselection=False)
        self.ranking_list.grid(row=1, column=0, rowspan=4, sticky='ew')
        ttk.Button(ranking, text='Move Up', command=lambda: self._move_ranking(-1)).grid(row=1, column=1, sticky='ew', padx=6)
        ttk.Button(ranking, text='Move Down', command=lambda: self._move_ranking(1)).grid(row=2, column=1, sticky='ew', padx=6)
        self.save_ranking_button = ttk.Button(ranking, text='Save Session Ranking', command=lambda: self._save_ranking(True), state='disabled')
        self.save_ranking_button.grid(row=3, column=1, sticky='ew', padx=6)

    @staticmethod
    def _entry(parent: ttk.Widget, row: int, label: str, variable: tk.Variable) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', padx=4, pady=3)
        ttk.Entry(parent, textvariable=variable, width=42).grid(row=row, column=1, sticky='ew', padx=4, pady=3)
        parent.columnconfigure(1, weight=1)

    @staticmethod
    def _combo(parent: ttk.Widget, row: int, label: str, variable: tk.Variable, values: tuple[str, ...]) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', padx=4, pady=3)
        ttk.Combobox(parent, textvariable=variable, values=values, state='readonly').grid(row=row, column=1, sticky='ew', padx=4, pady=3)
        parent.columnconfigure(1, weight=1)

    def _directory_entry(self, parent: ttk.Widget, row: int, label: str, variable: tk.StringVar, callback=None) -> None:
        self._entry(parent, row, label, variable)
        def choose() -> None:
            selected = filedialog.askdirectory(initialdir=str(variable.get() or Path.home()))
            if selected:
                variable.set(selected)
                if callback:
                    callback()
        ttk.Button(parent, text='Browse', command=choose).grid(row=row, column=2, padx=4, pady=3)

    def _refresh_matriculus_preview(self) -> None:
        if self.metadata is not None:
            return
        try:
            cfg = self.study_config['participant']
            manager = MetadataManager(Path(self.output_root.get()), self.study_config['study']['name'])
            self.participant_id.set(manager.next_matriculus(str(cfg['matriculus_prefix']), int(cfg['matriculus_width'])))
        except Exception as exc:
            self.participant_id.set('ERROR')
            self.status_text.set(f'Cannot generate matriculus: {exc}')

    def _create_session(self) -> None:
        if self.metadata is not None:
            messagebox.showerror('Session exists', 'Close this application before creating another participant session.')
            return
        try:
            seed_value = int(self.seed.get()) if self.seed.get().strip() else None
            seed_value, schedule = build_randomized_schedule(self.conditions, self.repetitions.get(), seed=seed_value)
            metadata = MetadataManager(Path(self.output_root.get()), self.study_config['study']['name'])
            participant_cfg = self.study_config['participant']
            participant_id = metadata.next_matriculus(str(participant_cfg['matriculus_prefix']), int(participant_cfg['matriculus_width']))
        except (ValueError, TypeError, OSError) as exc:
            messagebox.showerror('Invalid session settings', str(exc))
            return
        self.participant_id.set(participant_id)
        session_id = datetime.now().strftime('session_%Y%m%d_%H%M%S')
        participant = {
            'participant_id': participant_id,
            'matriculus': participant_id,
            'age': self.age.get().strip() or None,
            'teleoperation_arm': self.handedness.get(),
            'handedness': self.handedness.get(),
            'experience': {
                'robotics': self.robotics_experience.get(),
                'haptics': self.haptics_experience.get(),
            },
            'notes': self.participant_notes.get().strip(),
            'created_at': now_iso(),
        }
        session = {
            'session_id': session_id,
            'participant_id': participant_id,
            'created_at': now_iso(),
            'environment': self.environment.get(),
            'world': self.world.get().strip(),
            'task': self.task.get().strip(),
            'recording_profile': self.recording_profile.get(),
            'randomization_seed': seed_value,
            'repetitions': self.repetitions.get(),
            'study_config': str(self.study_config_path),
            'topics_config': str(self.topics_config_path),
            'schedule': schedule,
            'modality_ranking': None,
        }
        try:
            session_dir = metadata.create_session(participant, session, schedule)
        except (OSError, ValueError) as exc:
            messagebox.showerror('Cannot create session', str(exc))
            return
        self.metadata = metadata
        self.seed.set(str(seed_value))
        self.session = session
        self.schedule = schedule
        self.current_index = 0
        self._populate_schedule()
        self.start_button.configure(state='normal')
        self.save_ranking_button.configure(state='normal')
        self.status_text.set(f'Session created at {session_dir}. Matriculus: {participant_id}. Random seed: {seed_value}')
        self._update_trial_preview()

    @staticmethod
    def _schedule_row_values(trial: dict[str, Any]) -> tuple[Any, ...]:
        where = trial.get('world') or trial['repetition_block']
        return (trial['trial_number'], trial['label'], where, trial['status'])

    def _trial_world(self, trial: dict[str, Any]) -> str:
        """World of a scheduled trial; the session field is only a fallback."""
        return str(trial.get('world') or self.world.get()).strip()

    def _trial_task(self, trial: dict[str, Any]) -> str:
        return str(trial.get('task') or self.task.get()).strip()

    def _populate_schedule(self) -> None:
        for item in self.schedule_tree.get_children():
            self.schedule_tree.delete(item)
        for trial in self.schedule:
            self.schedule_tree.insert('', 'end', iid=trial['trial_id'], values=self._schedule_row_values(trial))

    def _populate_ranking(self) -> None:
        self.ranking_list.delete(0, tk.END)
        for condition in self.conditions:
            self.ranking_list.insert(tk.END, condition.label)

    def _move_ranking(self, delta: int) -> None:
        selection = self.ranking_list.curselection()
        if not selection:
            return
        index = selection[0]
        new_index = index + delta
        if new_index < 0 or new_index >= self.ranking_list.size():
            return
        value = self.ranking_list.get(index)
        self.ranking_list.delete(index)
        self.ranking_list.insert(new_index, value)
        self.ranking_list.selection_set(new_index)
        self.ranking_saved = False
        if self.metadata is not None:
            self._save_ranking(False)

    def _ranking_values(self) -> list[str]:
        return [self.ranking_list.get(index) for index in range(self.ranking_list.size())]

    def _save_ranking(self, show_message: bool) -> None:
        if self.metadata is None:
            return
        self.metadata.save_session_ranking(self._ranking_values())
        self.ranking_saved = True
        self._emit_event('SESSION_RANKING_UPDATED', {'ranking': self._ranking_values()})
        self.status_text.set('Session modality ranking saved.')
        if show_message:
            messagebox.showinfo('Ranking saved', 'The current best-to-worst modality ranking has been saved.')

    def _copy_launch_command(self) -> None:
        command = self.launch_command.get().strip()
        if not command:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(command)
        self.root.update()
        self.status_text.set('Expected teleop launch command copied to clipboard.')

    def _copy_sim_launch_command(self) -> None:
        command = self.sim_launch_command.get().strip()
        if not command or command.startswith('N/A'):
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(command)
        self.root.update()
        self.status_text.set('Simulation launch command copied to clipboard.')

    def _toggle_practice_mode(self) -> None:
        """Show the practice (tutorial world, not recorded) commands instead of the trial's."""
        if self.current_trial is not None:
            return
        self.practice_mode = not self.practice_mode
        self._update_trial_preview()

    def _practice_spec(self) -> dict[str, Any]:
        practice = self.study_config.get('practice') or {}
        condition = str(practice.get('condition', 'C')).upper()
        return {
            'world': str(practice.get('world', 'tutorial')),
            'condition': condition,
            'renderer': resolve_condition(condition)['renderer'],
        }

    def _set_launch_commands(self, *, world: str, task: str, condition: str) -> None:
        environment = self.environment.get()
        if environment == 'simulation':
            self.sim_launch_command.set(build_sim_launch_command(world=world))
        else:
            self.sim_launch_command.set('N/A (real robot: set up the physical scene for this world)')
        self.launch_command.set(build_teleop_launch_command(
            environment=environment,
            task=task,
            world=world,
            condition=condition,
        ))

    def _current_pending_trial(self) -> dict[str, Any] | None:
        while self.current_index < len(self.schedule):
            trial = self.schedule[self.current_index]
            if trial['status'] == 'pending':
                return trial
            self.current_index += 1
        return None

    def _update_trial_preview(self) -> None:
        if self.practice_mode and self.current_trial is None:
            practice = self._practice_spec()
            self.current_trial_text.set(
                f"PRACTICE (not recorded): condition {practice['condition']} in {practice['world']}")
            self._set_launch_commands(
                world=practice['world'],
                task=self.task.get(),
                condition=practice['condition'],
            )
            if self.practice_button is not None:
                self.practice_button.configure(text='Back to the scheduled trial')
            return
        if self.practice_button is not None:
            self.practice_button.configure(text='Practice commands (not recorded)')
        trial = self.current_trial or self._current_pending_trial()
        if trial is None:
            if self.schedule:
                self.current_trial_text.set('Session complete')
                self.launch_command.set('')
                self.sim_launch_command.set('')
            return
        prefix = 'RECORDING' if self.current_trial else 'NEXT'
        renderer = trial.get('renderer') or 'N/A'
        world = self._trial_world(trial)
        self.current_trial_text.set(
            f"{prefix}: {trial['trial_id']} — {trial['label']} in {world}  (renderer: {renderer})")
        self._set_launch_commands(
            world=world,
            task=self._trial_task(trial),
            condition=trial['condition'],
        )

    def _profile_topics(self) -> list[str]:
        groups = self.topics_config['profiles'][self.recording_profile.get()]['groups']
        topics: list[str] = []
        seen: set[str] = set()
        for group in groups:
            for topic in self.topics_config['topic_groups'][group]:
                if topic not in seen:
                    seen.add(topic)
                    topics.append(topic)
        return topics

    def _missing_topics_for(self, trial: dict[str, Any]) -> dict[str, list[str]]:
        available = self.node.available_topics()
        checks = self.topics_config.get('preflight', {})
        result = {'core': [t for t in checks.get('core_topics', []) if t not in available], 'F': [], 'B': []}
        if uses_guidance(trial['condition']):
            result['F'] = [t for t in checks.get('f_condition_topics', []) if t not in available]
        if uses_blending(trial['condition']):
            result['B'] = [t for t in checks.get('b_condition_topics', []) if t not in available]
        return result

    def _start_snapshot(self, trial_dir: Path) -> None:
        """Capture the system/parameter snapshot in the background.

        It shells out to ros2/git many times and can take many seconds. It runs
        after the recorder has been started, never in front of it, so pressing
        "Start Trial" begins recording at once.
        """
        self._snapshot_job = start_snapshot_async(
            trial_dir=trial_dir,
            repository_path=Path(self.repository_path.get()) if self.repository_path.get().strip() else None,
            parameter_nodes=list(self.study_config['snapshot']['parameter_nodes']),
            package_names=list(self.study_config['snapshot']['package_names']),
        )
        self._snapshot_error_reported = False
        self._recording_ready_pending = True
        self._recording_requested_monotonic = time.monotonic()

    def _wait_snapshot(self, timeout_s: float = 20.0) -> None:
        """Let a snapshot still running finish before the trial folder is finalized or removed."""
        job = self._snapshot_job
        if job is not None and not job.done:
            self.status_text.set('Finishing the system snapshot...')
            self.root.update_idletasks()
            job.join(timeout_s)

    def _start_trial(self) -> None:
        if self.metadata is None or self.session is None or self.bag_manager.running:
            return
        trial = self._current_pending_trial()
        if trial is None:
            messagebox.showinfo('Session complete', 'No pending trials remain.')
            return
        if self.practice_mode:
            self.practice_mode = False
            self._update_trial_preview()
        missing = self._missing_topics_for(trial)
        missing_all = missing['core'] + missing['F'] + missing['B']
        if missing_all:
            warning = 'The following expected topics are not currently visible:\n\n' + '\n'.join(missing_all)
            warning += '\n\nSome guidance topics appear only after the active arm and ProDMP generalization are ready. Continue only if this is expected.'
            if not messagebox.askyesno('Preflight warning', warning):
                return
        trial_data = dict(trial)
        trial_data.update({
            'participant_id': self.session['participant_id'],
            'session_id': self.session['session_id'],
            'environment': self.environment.get(),
            'world': self._trial_world(trial),
            'task': self._trial_task(trial),
            'recording_profile': self.recording_profile.get(),
            'status': 'starting',
            'started_at': now_iso(),
            'expected_launch_command': self.launch_command.get(),
            'expected_sim_launch_command': self.sim_launch_command.get(),
            'preflight_missing_topics': missing,
            'subjective': {},
        })
        try:
            trial_dir = self.metadata.create_trial_dir(trial_data)
            topics = self._profile_topics()
            (trial_dir / 'recorded_topics.txt').write_text('\n'.join(topics) + '\n', encoding='utf-8')
            self.metadata.write_yaml(trial_dir / 'trial.yaml', trial_data)
            bag_command = self.bag_manager.start(
                output_path=trial_dir / 'bag',
                topics=topics,
                log_path=trial_dir / 'recorder.log',
                storage_id=str(self.study_config['rosbag'].get('storage_id', '')),
                compression_mode=str(self.study_config['rosbag'].get('compression_mode', '')),
                compression_format=str(self.study_config['rosbag'].get('compression_format', '')),
            )
            self._start_snapshot(trial_dir)
        except Exception as exc:
            messagebox.showerror('Failed to start trial', str(exc))
            self.status_text.set(f'Failed to start trial: {exc}')
            return
        trial_data['bag_command'] = bag_command
        trial_data['bag_pid'] = self.bag_manager.pid
        trial_data['status'] = 'recording'
        self.current_trial = trial_data
        self.current_trial_dir = trial_dir
        self.events_path = trial_dir / 'events.jsonl'
        self.started_monotonic = time.monotonic()
        self.metadata.write_yaml(trial_dir / 'trial.yaml', trial_data)
        self._emit_event('TRIAL_START')
        trial['status'] = 'recording'
        self._refresh_schedule_row(trial)
        self.start_button.configure(state='disabled')
        for button in (self.success_button, self.failure_button, self.abort_button, self.note_button):
            button.configure(state='normal')
        self.status_text.set(f"Recording to {trial_dir / 'bag'}")
        self._update_trial_preview()

    def _finish_trial(self, outcome: str) -> None:
        if self.current_trial is None or self.metadata is None or self.current_trial_dir is None:
            return
        event_name = {'success': 'TASK_SUCCESS', 'failure': 'TASK_FAILURE', 'aborted': 'TRIAL_ABORT'}.get(outcome, 'TRIAL_STOP')
        self._emit_event(event_name, {'outcome': outcome})
        self._emit_event('TRIAL_END', {'outcome': outcome})
        time.sleep(0.25)
        self._wait_snapshot()
        bag_code = self.bag_manager.stop()
        duration = 0.0 if self.started_monotonic is None else time.monotonic() - self.started_monotonic
        subjective = {
            f"{key}_1_100": int(variable.get())
            for key, variable in self.rating_vars.items()
        }
        self.current_trial.update({
            'ended_at': now_iso(),
            'duration_s': round(duration, 3),
            'status': 'complete' if outcome != 'aborted' else 'aborted',
            'outcome': outcome,
            'rosbag_returncode': bag_code,
            'subjective': subjective,
            'notes': self.trial_notes.get().strip(),
        })
        self.metadata.write_yaml(self.current_trial_dir / 'trial.yaml', self.current_trial)
        self.metadata.append_trial_row(self.current_trial)
        schedule_trial = self.schedule[self.current_index]
        schedule_trial['status'] = self.current_trial['status']
        schedule_trial['outcome'] = outcome
        self._refresh_schedule_row(schedule_trial)
        if self.metadata.session_dir is not None:
            self.metadata.write_yaml(self.metadata.session_dir / 'trial_schedule.yaml', {'trials': self.schedule})
        self.current_index += 1
        self.current_trial = None
        self.current_trial_dir = None
        self.events_path = None
        self.started_monotonic = None
        self.elapsed_text.set('00:00.0')
        default_rating = int(self.study_config['post_trial_ratings']['default'])
        for variable in self.rating_vars.values():
            variable.set(default_rating)
        self.trial_notes.set('')
        for button in (self.success_button, self.failure_button, self.abort_button, self.note_button):
            button.configure(state='disabled')
        if self._current_pending_trial() is not None:
            self.start_button.configure(state='normal')
            self.status_text.set(f'Trial saved with outcome: {outcome}. Ready for the next randomized condition.')
        else:
            self.start_button.configure(state='disabled')
            self.status_text.set('Session complete. Save the final best-to-worst modality ranking before closing.')
        self._update_trial_preview()

    def _add_note(self) -> None:
        if self.current_trial is None:
            return
        note = simpledialog.askstring('Experiment event', 'Event/note text:')
        if note:
            self._emit_event('EXPERIMENTER_NOTE', {'text': note})
            self.status_text.set(f'Event recorded: {note}')

    def _emit_event(self, event_name: str, payload: dict[str, Any] | None = None) -> None:
        event = {'event': event_name}
        source = self.current_trial or self._current_pending_trial()
        if source:
            event.update({
                'participant_id': self.session.get('participant_id') if self.session else None,
                'session_id': self.session.get('session_id') if self.session else None,
                'trial_id': source.get('trial_id'),
                'condition': source.get('condition'),
                'renderer': source.get('renderer'),
                'label': source.get('label'),
            })
        if payload:
            event.update(payload)
        enriched = self.node.publish_event(event)
        if self.events_path is not None:
            MetadataManager.append_event(self.events_path, enriched)

    def _refresh_schedule_row(self, trial: dict[str, Any]) -> None:
        self.schedule_tree.item(trial['trial_id'], values=self._schedule_row_values(trial))
        self.schedule_tree.see(trial['trial_id'])

    def _refresh_health(self) -> None:
        available = self.node.available_topics()
        trial = self.current_trial or self._current_pending_trial()
        if trial is None:
            core = self.topics_config.get('preflight', {}).get('core_topics', [])
            missing = [topic for topic in core if topic not in available]
            self.health_text.set(f'Visible topics: {len(available)} | Missing core: ' + (', '.join(missing) if missing else 'none'))
            return
        missing = self._missing_topics_for(trial)
        lines = [f'Visible topics: {len(available)}']
        for key in ('core', 'F', 'B'):
            if missing[key]:
                lines.append(f'Missing {key}: ' + ', '.join(missing[key]))
            elif key == 'core' or (key == 'F' and uses_guidance(trial['condition'])) or (key == 'B' and uses_blending(trial['condition'])):
                lines.append(f'{key} preflight: OK')
        self.health_text.set('\n'.join(lines))

    def _tick(self) -> None:
        if self.started_monotonic is not None:
            elapsed = time.monotonic() - self.started_monotonic
            minutes = int(elapsed // 60)
            seconds = elapsed - 60 * minutes
            self.elapsed_text.set(f'{minutes:02d}:{seconds:04.1f}')
            if not self.bag_manager.running and self.current_trial is not None:
                self.status_text.set('WARNING: rosbag recorder is no longer running. Finish/abort the trial and inspect recorder.log.')
            self._poll_recording_state()
        self.root.after(200, self._tick)

    def _poll_recording_state(self) -> None:
        """Report, without blocking, when the recorder is capturing and if the snapshot failed."""
        if self._recording_ready_pending and self.current_trial is not None:
            waited = time.monotonic() - self._recording_requested_monotonic
            confirmed = self.bag_manager.subscribed('/experiment/events')
            if confirmed or waited > 5.0:
                self._recording_ready_pending = False
                # Lands in the bag too: everything before it may be missing from it.
                self._emit_event('RECORDING_READY', {'latency_s': round(waited, 3), 'confirmed': confirmed})
        job = self._snapshot_job
        if job is not None and job.done and job.error and not self._snapshot_error_reported:
            self._snapshot_error_reported = True
            self.status_text.set(f'WARNING: the system snapshot failed ({job.error}); the trial itself is unaffected.')

    def _on_close(self) -> None:
        if self.bag_manager.running:
            if not messagebox.askyesno('Recording active', 'A trial is still recording. Abort it and close?'):
                return
            self._finish_trial('aborted')
        if self.metadata is not None and not self.ranking_saved:
            if messagebox.askyesno('Save ranking', 'Save the current session modality ranking before closing?'):
                self._save_ranking(False)
        self.root.destroy()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ExperimentEventNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    root = tk.Tk()
    ExperimentApp(root, node)
    try:
        root.mainloop()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        spin_thread.join(timeout=2.0)


if __name__ == '__main__':
    main()
