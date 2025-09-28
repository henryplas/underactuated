# pendulum_env.py
# Minimal pendulum simulator with clean controller hooks.

from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation  

# ---------- Parameters ----------
@dataclass
class Params:
    m: float = 1.0       # kg
    l: float = 1.0       # m (rod length)
    b: float = 0.05      # N·m·s/rad (viscous damping at joint)
    g: float = 9.81      # m/s^2
    umax: float = 2.5    # N·m (torque saturation)

# ---------- Helpers ----------
def tip_xy(theta, p: Params):
    """
    Pivot at (0,0). Theta=0 is down; upright is pi.
    Returns (x, y) for the bob.
    """
    x = p.l * np.sin(theta)
    y = -p.l * np.cos(theta)
    return x, y

def wrap_to_pi(a):
    """Wrap angle to (-pi, pi]."""
    return (a + np.pi) % (2*np.pi) - np.pi

def energy(theta, theta_dot, p: Params):
    """Total mechanical energy with zero at hanging-down (theta=0)."""
    T = 0.5 * (p.m * p.l**2) * theta_dot**2
    V = p.m * p.g * p.l * (1 - np.cos(theta))
    return T + V

# ---------- Dynamics ----------
def f_continuous(x, u, p: Params):
    """
    x = [theta, theta_dot]
    Dynamics: m l^2 theta_ddot + b theta_dot + m g l sin(theta) = u
    """
    theta, theta_dot = x
    # saturate torque
    u = np.clip(u, -p.umax, p.umax)
    theta_ddot = (u - p.b * theta_dot - p.m * p.g * p.l * np.sin(theta)) / (p.m * p.l**2)
    return np.array([theta_dot, theta_ddot])

def rk4_step(x, u, dt, p: Params):
    k1 = f_continuous(x, u, p)
    k2 = f_continuous(x + 0.5*dt*k1, u, p)
    k3 = f_continuous(x + 0.5*dt*k2, u, p)
    k4 = f_continuous(x + dt*k3, u, p)
    return x + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

# ---------- Demo ----------

def animate_pendulum(ts, xs, p: Params, speed=1.0, trail_seconds=1.5, save_path=None):
    """
    Visualize a trajectory (ts, xs) as a simple pendulum animation.

    speed: playback speed multiplier (1.0 = real-time)
    trail_seconds: length of faded tip trail
    save_path: optional 'pendulum.gif' or 'pendulum.mp4' (requires pillow/ffmpeg)
    """
    # Tip positions over time
    x_tip = p.l * np.sin(xs[:, 0])
    y_tip = -p.l * np.cos(xs[:, 0])

    # Figure/axes
    fig, ax = plt.subplots(figsize=(5, 5))
    L = p.l * 1.15
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_aspect('equal', 'box')
    ax.grid(True, alpha=0.25)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title('Pendulum')

    # Draw pivot
    ax.plot(0, 0, 'ko', ms=6, zorder=5)

    # Artists to update
    rod, = ax.plot([0, x_tip[0]], [0, y_tip[0]], lw=3)
    bob, = ax.plot([x_tip[0]], [y_tip[0]], 'o', ms=12)
    trail, = ax.plot([], [], lw=1.5, alpha=0.6)
    time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)

    # Frame timing
    dt = float(np.mean(np.diff(ts))) if len(ts) > 1 else 0.01
    target_fps = 60.0
    step = max(1, int(round((1.0 / target_fps) / (dt * speed))))
    idxs = np.arange(0, len(ts), step)

    # Trail length in frames
    trail_len = max(1, int(trail_seconds / (dt * step)))

    def init():
        rod.set_data([0, x_tip[0]], [0, y_tip[0]])
        bob.set_data([x_tip[0]], [y_tip[0]])
        trail.set_data([], [])
        time_text.set_text('')
        return rod, bob, trail, time_text

    def update(ii):
        k = idxs[ii]
        # Update rod and bob
        rod.set_data([0, x_tip[k]], [0, y_tip[k]])
        bob.set_data([x_tip[k]], [y_tip[k]])
        # Update trail
        k0 = max(0, k - trail_len * step)
        trail.set_data(x_tip[k0:k+1], y_tip[k0:k+1])
        # Time label
        time_text.set_text(f"t = {ts[k]:.2f} s")
        return rod, bob, trail, time_text

    ani = animation.FuncAnimation(
        fig, update, frames=len(idxs), init_func=init,
        interval=1000.0 / target_fps, blit=True
    )

    if save_path:
        try:
            # Use pillow writer for GIF; needs `pip install pillow`
            ani.save(save_path, writer='pillow', fps=target_fps)
            print(f"Saved animation to {save_path}")
        except Exception as e:
            print(f"Could not save animation ({e}). Showing on screen instead.")

    plt.show()
    return ani


if __name__ == "__main__":
    env = PendulumEnv(Params())
    