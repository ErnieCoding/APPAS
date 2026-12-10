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
PARAM_LABELS = (
    ('Grasp height in arm base (mm)', 'grasp_z_mm', -7.0, -7.0),
    ('Hover above grasp (mm)', 'hover_above_grasp_mm', 35.0, 35.0),
    ('Left jaw bias (mm)', 'left_bias_mm', 0.0, 0.0),
    ('Gripper open (0-100)', 'gripper_open', 15.0, 20.0),
    ('Radial tilt (deg)', 'tilt_deg', 4.0, 15.0),
)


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
        saved_speed = float(calib.get('grasp_max_speed_deg_s', 15.0))
        self.control.set_speed(saved_speed)
        box = ttk.Frame(root, padding=12)
        box.pack(fill='both', expand=True)
        ttk.Label(box, text='Grasp calibration', font=('TkDefaultFont', 15, 'bold')).pack(anchor='w')
        ttk.Label(box, text='Detects bolts & nuts together and selects the matching grasp profile automatically.').pack(anchor='w', pady=(2, 8))
        params = ttk.Frame(box)
        params.pack(fill='x')
        ttk.Label(params, text='Bolts', font=('TkDefaultFont', 10, 'bold')).grid(row=0, column=1, padx=8, pady=(0, 2))
        ttk.Label(params, text='Nuts', font=('TkDefaultFont', 10, 'bold')).grid(row=0, column=2, padx=8, pady=(0, 2))
        saved_bolts = calib.get('grasp_params', {})
        saved_nuts = calib.get('nut_grasp_params', {})
        self.bolt_fields = []
        self.nut_fields = []
        for i, (label, key, bolt_def, nut_def) in enumerate(PARAM_LABELS, start=1):
            ttk.Label(params, text=label).grid(row=i, column=0, sticky='w')
            b_val = grasp_z_mm if (key == 'grasp_z_mm' and grasp_z_mm is not None) else saved_bolts.get(key, bolt_def)
            n_val = saved_nuts.get(key, saved_bolts.get(key, nut_def) if key != 'tilt_deg' else nut_def)
            for col_idx, (val, bucket) in enumerate(((b_val, self.bolt_fields), (n_val, self.nut_fields)), start=1):
                entry = ttk.Entry(params, width=9)
                entry.insert(0, str(val))
                entry.grid(row=i, column=col_idx, padx=8, pady=2)
                bucket.append(entry)
        self.fields = self.bolt_fields + self.nut_fields
        speed_row = len(PARAM_LABELS) + 1
        ttk.Label(params, text='Max speed (deg/s)').grid(row=speed_row, column=0, sticky='w')
        self.max_speed_entry = ttk.Entry(params, width=9)
        self.max_speed_entry.insert(0, str(saved_speed))
        self.max_speed_entry.grid(row=speed_row, column=1, padx=8, pady=2)
        ttk.Label(params, text='(shared)').grid(row=speed_row, column=2, sticky='w', padx=8)
        self.fields.append(self.max_speed_entry)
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

    @staticmethod
    def _read_box_params(fields):
        vals = [float(e.get()) for e in fields]
        if not all(map(math.isfinite, vals)) or vals[1] <= 0 or not (0.0 <= vals[3] <= 100.0):
            raise ValueError
        return {
            'grasp_z_mm': vals[0],
            'hover_above_grasp_mm': vals[1],
            'left_bias_mm': vals[2],
            'gripper_open': vals[3],
            'tilt_deg': vals[4],
        }

    def _read_max_speed(self):
        speed = float(self.max_speed_entry.get())
        if not math.isfinite(speed) or not (15.0 <= speed <= 60.0):
            raise ValueError('Max speed must be between 15 and 60 deg/s.')
        return speed

    def _on_space(self, _event=None):
        self.next_step()
        return 'break'

    def next_step(self):
        if self.worker is not None and self.worker.is_alive():
            self.control.next_step()

    def release_gripper(self):
        try:
            open_pos = max(float(self.bolt_fields[3].get()), float(self.nut_fields[3].get()))
        except ValueError:
            open_pos = 20.0
        self.control.release_gripper(open_pos)

    def go_home(self):
        if self.worker is not None or self.closing:
            return
        try:
            open_pos = float(self.bolt_fields[3].get())
        except ValueError:
            open_pos = 15.0
        try:
            self.control.set_speed(self._read_max_speed())
        except ValueError as exc:
            self.line(str(exc) or 'Max speed must be between 15 and 60 deg/s.')
            return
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
            bolt_p = self._read_box_params(self.bolt_fields)
            nut_p = self._read_box_params(self.nut_fields)
            max_speed = self._read_max_speed()
        except ValueError as exc:
            self.line(str(exc) or 'Enter valid numbers (positive hover, gripper open 0-100, max speed 15-60 deg/s).')
            return
        self.control.set_speed(max_speed)
        nut_params = {
            'grasp_z_m': nut_p['grasp_z_mm'] / 1000.0,
            'hover_above_grasp_m': nut_p['hover_above_grasp_mm'] / 1000.0,
            'left_bias_m': nut_p['left_bias_mm'] / 1000.0,
            'gripper_open': nut_p['gripper_open'],
            'tilt_deg': nut_p['tilt_deg'],
        }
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
                fn = self.control.run_loop if loop else self.control.run
                fn(
                    bolt_p['grasp_z_mm'] / 1000.0,
                    bolt_p['hover_above_grasp_mm'] / 1000.0,
                    left_bias_m=bolt_p['left_bias_mm'] / 1000.0,
                    gripper_open=bolt_p['gripper_open'],
                    tilt_deg=bolt_p['tilt_deg'],
                    target_mode='both',
                    nut_params=nut_params,
                )
            except Exception as exc:
                self.events.put(f'Cycle ended: {exc}')

        self.worker = threading.Thread(target=cycle, name='bolt-grasp')
        self.worker.start()

    def save_calib(self):
        try:
            bolt_p = self._read_box_params(self.bolt_fields)
            nut_p = self._read_box_params(self.nut_fields)
            max_speed = self._read_max_speed()
        except ValueError as exc:
            self.line(str(exc) or 'Cannot save: enter valid numbers (positive hover, gripper open 0-100, max speed 15-60 deg/s).')
            return
        self.control.set_speed(max_speed)
        calib = json.loads(CALIB_PATH.read_text()) if CALIB_PATH.exists() else {}
        calib['grasp_params'] = bolt_p
        calib['nut_grasp_params'] = nut_p
        calib['grasp_max_speed_deg_s'] = max_speed
        CALIB_PATH.write_text(json.dumps(calib, indent=2) + '\n')
        self.line(f'Saved grasp_params, nut_grasp_params & max_speed={max_speed:g} to {CALIB_PATH.name}')

    def restore_calib(self):
        if self.worker is not None:
            self.line('Stop/reset before restoring calibration.')
            return
        calib = json.loads(CALIB_PATH.read_text()) if CALIB_PATH.exists() else {}
        saved_bolts = calib.get('grasp_params', {})
        saved_nuts = calib.get('nut_grasp_params', {})
        for idx, (_, key, bolt_def, nut_def) in enumerate(PARAM_LABELS):
            b_val = saved_bolts.get(key, bolt_def)
            n_val = saved_nuts.get(key, saved_bolts.get(key, nut_def) if key != 'tilt_deg' else nut_def)
            self.bolt_fields[idx].delete(0, 'end')
            self.bolt_fields[idx].insert(0, str(b_val))
            self.nut_fields[idx].delete(0, 'end')
            self.nut_fields[idx].insert(0, str(n_val))
        saved_speed = float(calib.get('grasp_max_speed_deg_s', 15.0))
        self.max_speed_entry.delete(0, 'end')
        self.max_speed_entry.insert(0, str(saved_speed))
        self.control.set_speed(saved_speed)
        self.line(f'Restored grasp_params, nut_grasp_params & max_speed={saved_speed:g}.')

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
