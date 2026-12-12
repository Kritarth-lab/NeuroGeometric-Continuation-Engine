import time, torch
from neuro_geometric_engine import NeuroGeometricEngine

def get_2x2_matmul_tensor(device):
    T = torch.zeros((4, 4, 4), device=device)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                T[2*i+j, 2*j+k, 2*i+k] = 1.0
    return T

def get_3x3_permanent_tensor(device):
    T = torch.zeros((9, 9, 9), device=device)
    for p0, p1, p2 in [(0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)]:
        T[p0, 3+p1, 6+p2] = 1.0
    return T

if __name__ == "__main__":
    engine = NeuroGeometricEngine(navigator_path="navigator_v1.pt")
    t0 = time.time()
    w1 = sum(int(engine.solve_real_tensor(get_2x2_matmul_tensor(engine.device), 7, 6.0, 9000+s)[0]) for s in range(25))
    w2 = sum(int(engine.solve_real_tensor(get_3x3_permanent_tensor(engine.device), 4, 40.0, 9500+s)[0]) for s in range(25))
    print(f"Done ({time.time()-t0:.1f}s) | 2x2 Strassen: {w1}/25 ({w1*4}%) | 3x3 Permanent: {w2}/25 ({w2*4}%)")
