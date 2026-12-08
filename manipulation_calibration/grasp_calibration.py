"""SO-101 grasp calibration GUI. Start the arm-only robot node and segmentation node first."""
import argparse
import json
import math
import pathlib
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import bus
from manipulation.grasp_control import GraspControl
from manipulation.manipulation_node import get_wrist_snapshot

CALIB_PATH = ROOT / 'manipulation_calibration' / 'manipulation_calib.json'
SPEED_TIERS = (15.0, 30.0, 45.0, 60.0)


class GraspWindow:
    def __init__(self, root, session, calib, grasp_z_mm=None):
        self.root = root
        root.title('SO-101 · Grasp calibration')
        self.events = queue.Queue()
        self.vis_queue = queue.Queue(maxsize=2)
        self.all_vis_queue = queue.Queue(maxsize=2)
        self.live_queue = queue.Queue(maxsize=1)
        self.control = GraspControl(session, calib, self.events.put, self._push_vis, self._push_all_vis)
        self.session = session
        self.worker = None
        self.closing = False
        self._live_photo = None
        self._seg_photo = None
        self._all_photo = None
        self.speed_idx = 0
        self.speed = SPEED_TIERS[self.speed_idx]
        self.control.set_speed(self.speed)
        box = ttk.Frame(root, padding=12)
        box.pack(fill='both', expand=True)
        ttk.Label(box, text='Grasp calibration', font=('TkDefaultFont', 15, 'bold')).pack(anchor='w')
        ttk.Label(box, text='Start moves the real arm. Clear the path from the current pose to home.').pack(anchor='w', pady=(2, 8))
        params = ttk.Frame(box)
        params.pack(fill='x')
        saved_params = calib.get('grasp_params', {})
        defaults = (
            grasp_z_mm if grasp_z_mm is not None else saved_params.get('grasp_z_mm', -15),
            saved_params.get('hover_above_grasp_mm', 35),
            saved_params.get('left_bias_mm', 12),
            saved_params.get('gripper_open', 15),
            saved_params.get('tilt_deg', 10),
        )
        self.fields = []
        for i, (label, initial) in enumerate((('Grasp height in arm base (mm)', defaults[0]),
                                                ('Hover above grasp (mm)', defaults[1]),
                                                ('Left jaw bias (mm)', defaults[2]),
                                                ('Gripper open (0-100)', defaults[3]),
                                                ('Radial tilt (deg)', defaults[4]))):
            ttk.Label(params, text=label).grid(row=i, column=0, sticky='w')
            entry = ttk.Entry(params, width=9)
            if initial is not None:
                entry.insert(0, str(initial))
            entry.grid(row=i, column=1, padx=8, pady=2)
            self.fields.append(entry)
        row = ttk.Frame(box)
        row.pack(fill='x', pady=8)
        self.start_button = ttk.Button(row, text='Step run', command=self.start, takefocus=False)
        self.start_button.pack(side='left')
        self.full_button = ttk.Button(row, text='Full run', command=lambda: self.start(full_run=True), takefocus=False)
        self.full_button.pack(side='left', padx=(4, 0))
        self.loop_button = ttk.Button(row, text='Full loop', command=lambda: self.start(full_run=True, loop=True), takefocus=False)
        self.loop_button.pack(side='left', padx=(4, 0))
        self.next_button = ttk.Button(row, text='Next step [Space]', command=self.next_step, state='disabled', takefocus=False)
        self.next_button.pack(side='left', padx=6)
        self.toggle_button = ttk.Button(row, command=self.toggle, takefocus=False)
        self.toggle_button.pack(side='left', padx=6)
        self._speed_label()
        self.release_button = ttk.Button(row, text='Release gripper', command=self.release_gripper, takefocus=False)
        self.release_button.pack(side='left', padx=6)
        self.home_button = ttk.Button(row, text='Home', command=self.go_home, takefocus=False)
        self.home_button.pack(side='left', padx=4)
        self.reset_button = ttk.Button(row, text='Reset', command=self.reset_state, takefocus=False)
        self.reset_button.pack(side='left', padx=4)
        self.save_button = ttk.Button(row, text='Save calib', command=self.save_calib, takefocus=False)
        self.save_button.pack(side='left', padx=4)
        self.restore_button = ttk.Button(row, text='Restore calib', command=self.restore_calib, takefocus=False)
        self.restore_button.pack(side='left', padx=4)
        self.stop_button = tk.Button(row, text='STOP  [Esc]', bg='#aa2636', fg='white', command=self.stop, takefocus=0)
        self.stop_button.pack(side='right')

        views = ttk.Frame(box)
        views.pack(fill='x', pady=(0, 8))
        live_box = ttk.LabelFrame(views, text='Live camera')
        live_box.pack(side='left', padx=(0, 6))
        self.live_label = ttk.Label(live_box, text='Waiting for camera...', width=38, anchor='center')
        self.live_label.pack()
        seg_box = ttk.LabelFrame(views, text='Target + bolt/jaw axis')
        seg_box.pack(side='left', padx=(0, 6))
        self.seg_label = ttk.Label(seg_box, text='No segmentation yet', width=38, anchor='center')
        self.seg_label.pack()
        all_box = ttk.LabelFrame(views, text='All detections (multi-color)')
        all_box.pack(side='left')
        self.all_label = ttk.Label(all_box, text='No segmentation yet', width=38, anchor='center')
        self.all_label.pack()

        self.log = tk.Text(box, height=8, width=90, wrap='word', state='disabled')
        self.log.pack(fill='both', expand=True)
        self.line('Idle. Enter the measured table Z; no movement until Start.')
        root.bind('<Escape>', lambda _: self.stop())
        root.bind('<space>', self._on_space)
        root.protocol('WM_DELETE_WINDOW', self.close)
        threading.Thread(target=self._poll_camera, name='cam-preview', daemon=True).start()
        root.after(50, self.drain)

    def _push_vis(self, frame_bgr):
        self._push_latest(self.vis_queue, frame_bgr)

    def _push_all_vis(self, frame_bgr):
        self._push_latest(self.all_vis_queue, frame_bgr)

    @staticmethod
    def _push_latest(q, item):
        try:
            q.put_nowait(item)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            q.put_nowait(item)

    def _poll_camera(self):
        while not self.closing:
            try:
                frame_bgr, _ = get_wrist_snapshot(self.session, timeout=1.0)
                if self.live_queue.full():
                    try:
                        self.live_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.live_queue.put_nowait(frame_bgr)
            except Exception:
                pass
            time.sleep(0.12)

    @staticmethod
    def _to_photo(frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((320, 240), Image.Resampling.BILINEAR)
        return ImageTk.PhotoImage(img)

    def line(self, text):
        self.log.configure(state='normal')
        self.log.insert('end', str(text) + '\n')
        self.log.see('end')
        self.log.configure(state='disabled')

    def _speed_label(self):
        self.toggle_button.configure(text=f'Max speed: {self.speed:g} deg/s')

    def toggle(self):
        self.speed_idx = (self.speed_idx + 1) % len(SPEED_TIERS)
        self.speed = SPEED_TIERS[self.speed_idx]
        self.control.set_speed(self.speed)
        self._speed_label()

    def _on_space(self, _event=None):
        self.next_step()
        return 'break'

    def next_step(self):
        if self.worker is not None and self.worker.is_alive():
            self.control.next_step()

    def release_gripper(self):
        try:
            open_pos = float(self.fields[3].get())
        except ValueError:
            open_pos = 15.0
        self.control.release_gripper(open_pos)

    def go_home(self):
        if self.worker is not None or self.closing:
            return
        try:
            open_pos = float(self.fields[3].get())
        except ValueError:
            open_pos = 15.0
        self.control.reset()
        self.control.set_step_mode(False)
        self.root.focus_set()
        self.start_button.configure(state='disabled')
        self.full_button.configure(state='disabled')
        self.loop_button.configure(state='disabled')
        self.home_button.configure(state='disabled')
        for e in self.fields:
            e.configure(state='disabled')

        def move():
            try:
                self.control.go_home(open_pos)
            except Exception as exc:
                self.events.put(f'Home ended: {exc}')

        self.worker = threading.Thread(target=move, name='arm-home')
        self.worker.start()

    def start(self, full_run=False, loop=False):
        if self.worker is not None or self.closing:
            return
        try:
            vals = [float(e.get()) for e in self.fields]
            grasp_z, hover, left_bias = vals[0] / 1000, vals[1] / 1000, vals[2] / 1000
            gripper_open, tilt_deg = vals[3], vals[4]
            if not all(map(math.isfinite, vals)) or hover <= 0 or not (0.0 <= gripper_open <= 100.0):
                raise ValueError
        except ValueError:
            self.line('Enter valid numbers (positive hover height, gripper open 0-100).')
            return
        self.control.reset()
        self.control.set_step_mode(not full_run)
        self.root.focus_set()
        self.start_button.configure(state='disabled')
        self.full_button.configure(state='disabled')
        self.loop_button.configure(state='disabled')
        self.home_button.configure(state='disabled')
        self.next_button.configure(state='disabled' if full_run else 'normal')
        for e in self.fields:
            e.configure(state='disabled')

        def cycle():
            try:
                if loop:
                    self.control.run_loop(grasp_z, hover, left_bias_m=left_bias, gripper_open=gripper_open, tilt_deg=tilt_deg)
                else:
                    self.control.run(grasp_z, hover, left_bias_m=left_bias, gripper_open=gripper_open, tilt_deg=tilt_deg)
            except Exception as exc:
                self.events.put(f'Cycle ended: {exc}')

        self.worker = threading.Thread(target=cycle, name='bolt-grasp')
        self.worker.start()

    def save_calib(self):
        try:
            vals = [float(e.get()) for e in self.fields]
            if not all(map(math.isfinite, vals)) or vals[1] <= 0:
                raise ValueError
        except ValueError:
            self.line('Cannot save: enter valid numbers (positive hover height in mm).')
            return
        params = {
            'grasp_z_mm': vals[0],
            'hover_above_grasp_mm': vals[1],
            'left_bias_mm': vals[2],
            'gripper_open': vals[3],
            'tilt_deg': vals[4],
        }
        calib = json.loads(CALIB_PATH.read_text()) if CALIB_PATH.exists() else {}
        calib['grasp_params'] = params
        CALIB_PATH.write_text(json.dumps(calib, indent=2) + '\n')
        self.line(f'Saved grasp_params: {params}')

    def restore_calib(self):
        if self.worker is not None:
            self.line('Stop/reset before restoring calibration.')
            return
        calib = json.loads(CALIB_PATH.read_text()) if CALIB_PATH.exists() else {}
        saved = calib.get('grasp_params', {})
        vals = (
            saved.get('grasp_z_mm', -15),
            saved.get('hover_above_grasp_mm', 35),
            saved.get('left_bias_mm', 12),
            saved.get('gripper_open', 15),
            saved.get('tilt_deg', 10),
        )
        for e, val in zip(self.fields, vals):
            e.delete(0, 'end')
            e.insert(0, str(val))
        self.line(f'Restored grasp_params: {dict(zip(("grasp_z_mm", "hover_above_grasp_mm", "left_bias_mm", "gripper_open", "tilt_deg"), vals))}')

    def stop(self):
        if self.worker is not None and self.worker.is_alive():
            self.control.stop()
            self.line('Stop requested. No automatic return home.')

    def reset_state(self):
        self.stop()
        self.control.reset()
        self._seg_photo = None
        self._all_photo = None
        self.seg_label.configure(image='', text='No segmentation yet')
        self.all_label.configure(image='', text='No segmentation yet')
        for q in (self.vis_queue, self.all_vis_queue):
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        if self.worker is None:
            self.start_button.configure(state='normal')
            self.full_button.configure(state='normal')
            self.loop_button.configure(state='normal')
            self.home_button.configure(state='normal')
            self.next_button.configure(state='disabled')
            for e in self.fields:
                e.configure(state='normal')
        self.line('State reset. Ready to start.')

    def close(self):
        self.closing = True
        self.start_button.configure(state='disabled')
        self.stop()

    def drain(self):
        while True:
            try:
                self.line(self.events.get_nowait())
            except queue.Empty:
                break
        try:
            live_bgr = self.live_queue.get_nowait()
            self._live_photo = self._to_photo(live_bgr)
            self.live_label.configure(image=self._live_photo, text='')
        except queue.Empty:
            pass
        try:
            seg_bgr = self.vis_queue.get_nowait()
            self._seg_photo = self._to_photo(seg_bgr)
            self.seg_label.configure(image=self._seg_photo, text='')
        except queue.Empty:
            pass
        try:
            all_bgr = self.all_vis_queue.get_nowait()
            self._all_photo = self._to_photo(all_bgr)
            self.all_label.configure(image=self._all_photo, text='')
        except queue.Empty:
            pass
        if self.worker is not None and not self.worker.is_alive():
            self.worker.join()
            self.worker = None
            if not self.closing:
                self.start_button.configure(state='normal')
                self.full_button.configure(state='normal')
                self.loop_button.configure(state='normal')
                self.home_button.configure(state='normal')
                self.next_button.configure(state='disabled')
                for e in self.fields:
                    e.configure(state='normal')
        if self.closing and self.worker is None:
            self.root.destroy()
            return
        self.root.after(50, self.drain)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grasp-z-mm', '--table-z-mm', dest='grasp_z_mm', type=float, help='grasp height in the SO-101 base frame (mm)')
    parser.add_argument('--standalone', action='store_true', help='auto-launch arm-only robot_node and segmentation_node')
    parser.add_argument('--port', default='/dev/ttyACM0', help='SO-101 serial port (for --standalone)')
    parser.add_argument('--wrist-camera', default='/dev/video0', help='wrist camera device (for --standalone)')
    parser.add_argument('--model', default='sam3', help='SAM model for segmentation_node (for --standalone)')
    bus.add_zenoh_args(parser)
    args = parser.parse_args()
    try:
        calib = json.loads(CALIB_PATH.read_text())
        for key in ('home_joints', 'view_joints', 'wrist_camera_intrinsics', 'wrist_camera_in_wrist_roll'):
            if not calib.get(key):
                parser.error(f'Missing {key} in {CALIB_PATH}')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    procs = []
    if args.standalone:
        procs.append(subprocess.Popen([
            sys.executable, str(ROOT / 'robot' / 'robot_node.py'),
            '--arm-only', '--port', args.port, '--wrist-camera', args.wrist_camera,
        ]))
        procs.append(subprocess.Popen([
            sys.executable, str(ROOT / 'sam3_segmentation' / 'segmentation_node.py'),
            '--model', args.model,
        ]))

    root = tk.Tk()
    try:
        with bus.open_session(args) as session:
            app = GraspWindow(root, session, calib, args.grasp_z_mm)
            try:
                root.mainloop()
            finally:
                app.control.stop() if app.worker is not None else None
                if app.worker is not None:
                    app.worker.join()
                app.control.close()
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == '__main__':
    main()
