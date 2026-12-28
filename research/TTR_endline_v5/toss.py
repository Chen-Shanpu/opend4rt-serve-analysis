"""SI-unit flight under uniform gravity and quadratic drag. Used by flight4.py."""
import numpy as np

G = 9.80665
# Integrate the drag force by collocation at Gauss-Legendre nodes.
U, W = np.polynomial.legendre.leggauss(24)
U, W = (1 + U)/2, W/2
V = np.polynomial.legendre.legvander(2*U-1, len(U)-1)
L = np.polynomial.legendre
Q = np.column_stack([.5*(L.legval(2*U-1, L.legint(c))-L.legval(-1, L.legint(c)))
                     for c in np.eye(len(U))]) @ np.linalg.inv(V)

def integrate(times, velocity, drag):
    """Metres and seconds. Returns world displacement and velocity."""
    t = np.asarray(times, float).reshape(-1,1)
    g = np.array([0.,0.,-G])
    v = np.asarray(velocity)
    base = v + (t*U)[:,:,None]*g
    speed = base
    for _ in range(10):
        force = -drag*np.linalg.norm(speed,axis=2,keepdims=True)*speed
        speed = base + t[:,:,None]*(Q @ force)
    dx = t*v + t*t*(.5*g + np.einsum('ijk,j->ik',force,W*(1-U)))
    dv = v + t*(g + np.einsum('ijk,j->ik',force,W))
    return dx, dv
