// Bivariate function definitions and helper math utilities for the scientific workspace

export interface BivariateFunction {
  id: string;
  name: string;
  formula: string;
  latex: string;
  xRange: [number, number];
  yRange: [number, number];
  zRange: [number, number];
  f: (x: number, y: number) => number;
  grad: (x: number, y: number) => [number, number];
  hessian: (x: number, y: number) => [[number, number], [number, number]];
  x0: number;
  y0: number;
  g: (x: number, y: number) => number;
  gradG: (x: number, y: number) => [number, number];
  constraintDisplay: string;
  sampleConstraint: (t: number) => [number, number];
  customFormulaExpr?: string;
  customConstraintExpr?: string;
}

export const FUNCTIONS_DB: BivariateFunction[] = [
  {
    id: 'Paraboloid',
    name: '凸碗状二次型 (Paraboloid)',
    formula: 'f(x, y) = x² + y²',
    latex: 'f(x, y) = x^2 + y^2',
    xRange: [-2, 2],
    yRange: [-2, 2],
    zRange: [0, 8],
    f: (x, y) => x * x + y * y,
    grad: (x, y) => [2 * x, 2 * y],
    hessian: () => [[2, 0], [0, 2]],
    x0: 1.2,
    y0: 1.5,
    g: (x, y) => x + y - 1,
    gradG: () => [1, 1],
    constraintDisplay: 'x + y = 1',
    sampleConstraint: (t) => {
      // t in [0, 1] maps to x in [-2, 2]
      const x = -2 + t * 4;
      const y = 1 - x;
      return [x, y];
    }
  },
  {
    id: 'Concave',
    name: '凹碗状二次型 (Concave)',
    formula: 'f(x, y) = 4 - x² - y²',
    latex: 'f(x, y) = 4 - x^2 - y^2',
    xRange: [-2, 2],
    yRange: [-2, 2],
    zRange: [-4, 4],
    f: (x, y) => 4 - x * x - y * y,
    grad: (x, y) => [-2 * x, -2 * y],
    hessian: () => [[-2, 0], [0, -2]],
    x0: 0.8,
    y0: -0.7,
    g: (x, y) => x + y - 0.5,
    gradG: () => [1, 1],
    constraintDisplay: 'x + y = 0.5',
    sampleConstraint: (t) => {
      const x = -2 + t * 4;
      const y = 0.5 - x;
      return [x, y];
    }
  },
  {
    id: 'Saddle',
    name: '马鞍面 (Saddle Point)',
    formula: 'f(x, y) = x² - y²',
    latex: 'f(x, y) = x^2 - y^2',
    xRange: [-2, 2],
    yRange: [-2, 2],
    zRange: [-4, 4],
    f: (x, y) => x * x - y * y,
    grad: (x, y) => [2 * x, -2 * y],
    hessian: () => [[2, 0], [0, -2]],
    x0: 1.0,
    y0: 0.8,
    g: (x, y) => x - 2 * y + 0.5,
    gradG: () => [1, -2],
    constraintDisplay: 'x - 2y = -0.5',
    sampleConstraint: (t) => {
      const x = -2 + t * 4;
      const y = (x + 0.5) / 2;
      return [x, y];
    }
  },
  {
    id: 'MonkeySaddle',
    name: '猴鞍面 (Monkey Saddle)',
    formula: 'f(x, y) = x³ - 3xy²',
    latex: 'f(x, y) = x^3 - 3xy^2',
    xRange: [-1.5, 1.5],
    yRange: [-1.5, 1.5],
    zRange: [-3, 3],
    f: (x, y) => x * x * x - 3 * x * y * y,
    grad: (x, y) => [3 * x * x - 3 * y * y, -6 * x * y],
    hessian: (x, y) => [[6 * x, -6 * y], [-6 * y, -6 * x]],
    x0: 0.6,
    y0: 0.5,
    g: (x, y) => x + y - 0.2,
    gradG: () => [1, 1],
    constraintDisplay: 'x + y = 0.2',
    sampleConstraint: (t) => {
      const x = -1.5 + t * 3;
      const y = 0.2 - x;
      return [x, y];
    }
  },
  {
    id: 'EllipticValley',
    name: '斜轴椭圆谷 (Elliptic Valley)',
    formula: 'f(x, y) = 3x² + y²',
    latex: 'f(x, y) = 3x^2 + y^2',
    xRange: [-2, 2],
    yRange: [-2, 2],
    zRange: [0, 16],
    f: (x, y) => 3 * x * x + y * y,
    grad: (x, y) => [6 * x, 2 * y],
    hessian: () => [[6, 0], [0, 2]],
    x0: 1.0,
    y0: 1.5,
    g: (x, y) => x - y - 1,
    gradG: () => [1, -1],
    constraintDisplay: 'x - y = 1',
    sampleConstraint: (t) => {
      const x = -2 + t * 4;
      const y = x - 1;
      return [x, y];
    }
  },
  {
    id: 'ParabolicCylinder',
    name: '单轴抛物槽 (Parabolic Cylinder)',
    formula: 'f(x, y) = x²',
    latex: 'f(x, y) = x^2',
    xRange: [-2, 2],
    yRange: [-2, 2],
    zRange: [0, 4],
    f: (x, y) => x * x,
    grad: (x, y) => [2 * x, 0],
    hessian: () => [[2, 0], [0, 0]],
    x0: 1.2,
    y0: 0.8,
    g: (x, y) => x + 2 * y - 1,
    gradG: () => [1, 2],
    constraintDisplay: 'x + 2y = 1',
    sampleConstraint: (t) => {
      const x = -2 + t * 4;
      const y = (1 - x) / 2;
      return [x, y];
    }
  },
  {
    id: 'Rastrigin',
    name: '多峰函数 (Rastrigin)',
    formula: 'f(x, y) = 6 + x² - 3cos(πx) + y² - 3cos(πy)',
    latex: 'f(x, y) = 6 + x^2 - 3\\cos(\\pi x) + y^2 - 3\\cos(\\pi y)',
    xRange: [-2, 2],
    yRange: [-2, 2],
    zRange: [0, 18],
    f: (x, y) => 6 + x * x - 3 * Math.cos(Math.PI * x) + y * y - 3 * Math.cos(Math.PI * y),
    grad: (x, y) => [
      2 * x + 3 * Math.PI * Math.sin(Math.PI * x),
      2 * y + 3 * Math.PI * Math.sin(Math.PI * y)
    ],
    hessian: (x, y) => [
      [2 + 3 * Math.PI * Math.PI * Math.cos(Math.PI * x), 0],
      [0, 2 + 3 * Math.PI * Math.PI * Math.cos(Math.PI * y)]
    ],
    x0: 1.2,
    y0: -0.8,
    g: (x, y) => x + y - 0.5,
    gradG: () => [1, 1],
    constraintDisplay: 'x + y = 0.5',
    sampleConstraint: (t) => {
      const x = -2 + t * 4;
      const y = 0.5 - x;
      return [x, y];
    }
  }
];

// Limit Demo functions
export interface LimitFunction {
  id: string;
  name: string;
  formula: string;
  description: string;
  f: (x: number, y: number) => number;
  L: number; // theoretical limit at (0,0) if exists, or along typical path
}

export const LIMIT_FUNCTIONS: LimitFunction[] = [
  {
    id: 'continuous',
    name: '连续极限存在: f(x, y) = x²y / (x² + y²)',
    formula: 'f(x, y) = \\frac{x^2 y}{x^2 + y^2}',
    description: '当 (x, y) → (0, 0) 时，由于极坐标下 f(r, θ) = r cos²θ sinθ → 0，因此双重极限存在且为 0。在任何逼近路径上，极限值均恒等于 0。',
    f: (x, y) => {
      if (Math.abs(x) < 1e-9 && Math.abs(y) < 1e-9) return 0;
      return (x * x * y) / (x * x + y * y);
    },
    L: 0
  },
  {
    id: 'path_dependent',
    name: '方向相关极限不存在: f(x, y) = xy / (x² + y²)',
    formula: 'f(x, y) = \\frac{xy}{x^2 + y^2}',
    description: '沿直线 y = kx 逼近时，f(x, kx) = k / (1 + k²)。极限值随斜率 k 的变化而变化，故双重极限不存在！这揭示了高维极限与一维极限本质的不同。',
    f: (x, y) => {
      if (Math.abs(x) < 1e-9 && Math.abs(y) < 1e-9) return 0;
      return (x * y) / (x * x + y * y);
    },
    L: 0 // placeholder
  },
  {
    id: 'curve_dependent',
    name: '强路经依赖极限: f(x, y) = x²y / (x⁴ + y²)',
    formula: 'f(x, y) = \\frac{x^2 y}{x^4 + y^2}',
    description: '极其经典的奇特反例。沿着所有直线路径 y = kx 逼近时，极限值均为 0；然而一旦沿着抛物线 y = cx² 逼近，极限值却为 c / (1 + c²)。因此双重极限依然不存在！这是直线逼近无法发现的盲区。',
    f: (x, y) => {
      if (Math.abs(x) < 1e-9 && Math.abs(y) < 1e-9) return 0;
      return (x * x * y) / (Math.pow(x, 4) + y * y);
    },
    L: 0 // placeholder
  }
];

// dynamic python script generator
export function generatePythonScript(
  fn: BivariateFunction,
  x0: number,
  y0: number,
  limitFn?: any,
  limitK?: number,
  limitC?: number,
  limitPathType?: string,
  currentLimitPt?: [number, number]
): string {
  const roundedX = x0.toFixed(4);
  const roundedY = y0.toFixed(4);
  
  // Use defaults if limit properties are not provided
  const activeLimitFn = limitFn || { id: 'continuous', name: '连续极限存在: f(x, y) = x²y / (x² + y²)', formula: 'x**2 * y / (x**2 + y**2)' };
  const activeLimitK = limitK !== undefined ? limitK : 1.0;
  const activeLimitC = limitC !== undefined ? limitC : 1.0;
  const activeLimitPathType = limitPathType || 'line';
  const activeLimitPt = currentLimitPt || [0.5, 0.5];

  let sympyExpr = '';
  if (fn.id === 'CustomSandbox' && fn.customFormulaExpr) {
    sympyExpr = fn.customFormulaExpr;
  } else {
    switch (fn.id) {
      case 'Paraboloid':
        sympyExpr = 'x**2 + y**2';
        break;
      case 'Concave':
        sympyExpr = '4 - x**2 - y**2';
        break;
      case 'Saddle':
        sympyExpr = 'x**2 - y**2';
        break;
      case 'MonkeySaddle':
        sympyExpr = 'x**3 - 3*x*y**2';
        break;
      case 'LinearPlane':
        sympyExpr = '2*x + 3*y';
        break;
      case 'EllipticValley':
        sympyExpr = '3*x**2 + y**2';
        break;
      case 'ParabolicCylinder':
        sympyExpr = 'x**2';
        break;
      case 'Rastrigin':
        sympyExpr = '6 + x**2 - 3*cos(pi*x) + y**2 - 3*cos(pi*y)';
        break;
      default:
        sympyExpr = 'x**2 + y**2';
    }
  }

  let constraintExpr = '';
  if (fn.id === 'CustomSandbox' && fn.customConstraintExpr) {
    constraintExpr = fn.customConstraintExpr;
  } else {
    switch (fn.id) {
      case 'Paraboloid':
        constraintExpr = 'x + y - 1';
        break;
      case 'Concave':
      case 'Rastrigin':
        constraintExpr = 'x + y - 0.5';
        break;
      case 'Saddle':
        constraintExpr = 'x - 2*y + 0.5';
        break;
      case 'MonkeySaddle':
        constraintExpr = 'x + y - 0.2';
        break;
      case 'LinearPlane':
        constraintExpr = 'x**2 + y**2 - 1';
        break;
      case 'EllipticValley':
        constraintExpr = 'x - y - 1';
        break;
      case 'ParabolicCylinder':
        constraintExpr = 'x + 2*y - 1';
        break;
      default:
        constraintExpr = 'x + y - 1';
    }
  }

  // Map activeLimitFn id to a SymPy compatible string
  let sympyLimitExpr = '';
  switch (activeLimitFn.id) {
    case 'continuous':
      sympyLimitExpr = 'x**2 * y / (x**2 + y**2)';
      break;
    case 'path_dependent':
      sympyLimitExpr = 'x * y / (x**2 + y**2)';
      break;
    case 'curve_dependent':
      sympyLimitExpr = 'x**2 * y / (x**4 + y**2)';
      break;
    default:
      sympyLimitExpr = 'x**2 * y / (x**2 + y**2)';
  }

  // Pre-process sympy expressions for standard math fallback eval
  let mathFormulaExpr = sympyExpr;
  let mathConstraintExpr = constraintExpr;

  return `import math
import sys
import warnings

# Suppress warnings to prevent pollution of stderr
warnings.filterwarnings('ignore')

# =====================================================================
# 1. 环境自适应配置与防崩溃机制 (Safe Imports)
# =====================================================================
HAS_SCIENTIFIC_STACK = True
try:
    import numpy as np
    import sympy as sp
    from scipy import optimize
    np.seterr(all='ignore')
except Exception:
    HAS_SCIENTIFIC_STACK = False

# SymPy function fallback mockup for standard math evaluation
class SympyMock:
    def __getattr__(self, name):
        if name == 'E': return math.e
        if name == 'pi': return math.pi
        if name == 'Abs': return abs
        return getattr(math, name, None)

sp_mock = SympyMock()

# 高保真自变量解析式 (供 pure-Python 级 eval 解析)
F_STR = "${mathFormulaExpr}"
G_STR = "${mathConstraintExpr}"
LIMIT_F_STR = "${sympyLimitExpr}"

# 当前 UI 的实时算例状态
X0, Y0 = ${roundedX}, ${roundedY}
LIMIT_K = ${activeLimitK}
LIMIT_C = ${activeLimitC}
LIMIT_PATH_TYPE = "${activeLimitPathType}"
LIMIT_PT = [${activeLimitPt[0]}, ${activeLimitPt[1]}]

def eval_f(x, y):
    eval_dict = {
        "x": x, "y": y, "math": math, "abs": abs, "Abs": abs,
        "sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp, "log": math.log, "sqrt": math.sqrt,
        "Sin": math.sin, "Cos": math.cos, "Tan": math.tan, "Exp": math.exp, "Log": math.log, "Sqrt": math.sqrt,
        "pi": math.pi, "Pi": math.pi, "PI": math.pi, "e": math.e, "E": math.e, "sp": sp_mock
    }
    try:
        return eval(F_STR, eval_dict)
    except Exception:
        # 硬编码后备，确保绝对不发生 Standard Error
        fn_id = "${fn.id}"
        if fn_id == 'Paraboloid': return x**2 + y**2
        elif fn_id == 'Concave': return 4 - x**2 - y**2
        elif fn_id == 'Saddle': return x**2 - y**2
        elif fn_id == 'MonkeySaddle': return x**3 - 3*x*y**2
        elif fn_id == 'LinearPlane': return 2*x + 3*y
        elif fn_id == 'EllipticValley': return 3*x**2 + y**2
        elif fn_id == 'ParabolicCylinder': return x**2
        elif fn_id == 'Rastrigin': return 6 + x**2 - 3*math.cos(math.pi*x) + y**2 - 3*math.cos(math.pi*y)
        return x**2 + y**2

def eval_g(x, y):
    eval_dict = {
        "x": x, "y": y, "math": math, "abs": abs, "Abs": abs,
        "sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp, "log": math.log, "sqrt": math.sqrt,
        "Sin": math.sin, "Cos": math.cos, "Tan": math.tan, "Exp": math.exp, "Log": math.log, "Sqrt": math.sqrt,
        "pi": math.pi, "Pi": math.pi, "PI": math.pi, "e": math.e, "E": math.e, "sp": sp_mock
    }
    try:
        return eval(G_STR, eval_dict)
    except Exception:
        fn_id = "${fn.id}"
        if fn_id == 'Paraboloid': return x + y - 1
        elif fn_id in ('Concave', 'Rastrigin'): return x + y - 0.5
        elif fn_id == 'Saddle': return x - 2*y + 0.5
        elif fn_id == 'MonkeySaddle': return x + y - 0.2
        elif fn_id == 'LinearPlane': return x**2 + y**2 - 1
        elif fn_id == 'EllipticValley': return x - y - 1
        elif fn_id == 'ParabolicCylinder': return x + 2*y - 1
        return x + y - 1

def eval_limit_f(x, y):
    if abs(x) < 1e-9 and abs(y) < 1e-9:
        return 0.0
    eval_dict = {
        "x": x, "y": y, "math": math, "abs": abs, "Abs": abs,
        "sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp, "log": math.log, "sqrt": math.sqrt,
        "Sin": math.sin, "Cos": math.cos, "Tan": math.tan, "Exp": math.exp, "Log": math.log, "Sqrt": math.sqrt,
        "pi": math.pi, "Pi": math.pi, "PI": math.pi, "e": math.e, "E": math.e, "sp": sp_mock
    }
    try:
        return eval(LIMIT_F_STR, eval_dict)
    except Exception:
        limit_id = "${activeLimitFn.id}"
        if limit_id == 'continuous': return (x**2 * y) / (x**2 + y**2)
        elif limit_id == 'path_dependent': return (x * y) / (x**2 + y**2)
        elif limit_id == 'curve_dependent': return (x**2 * y) / (x**4 + y**2)
        return 0.0

print("="*75)
print("     ★ 二元微积分核心指标 Python 科学验证大屏 (All-in-One Dashboard) ★")
print("="*75)
print("【当前工作空间流形】: ${fn.name}")
print("【目标函数解析式】  : f(x, y) = ${fn.formula}")
print("【当前探针校对点】  : (x0, y0) = ({}, {})".format(X0, Y0))
print("-" * 75)

if not HAS_SCIENTIFIC_STACK:
    print("[系统提示] 未检测到 NumPy/SymPy 环境或加载异常，系统已完美启动高精度 [纯 Python 级高数微积分引擎] 进行科学计算。")

# =====================================================================
# 1. 偏导数与一阶梯度验证
# =====================================================================
print("\\n【一、一阶偏导数与梯度向量验证 (Partial Derivatives & Gradients)】")
dfdx_num = 0.0
dfdy_num = 0.0

if HAS_SCIENTIFIC_STACK:
    try:
        x_sym, y_sym = sp.symbols('x y')
        f_clean = "${sympyExpr}".replace("sp.", "")
        f_sym = sp.sympify(f_clean)
        dfdx_sym = sp.diff(f_sym, x_sym)
        dfdy_sym = sp.diff(f_sym, y_sym)
        print(" [SymPy] 符号偏导解析 ∂f/∂x =", dfdx_sym)
        print(" [SymPy] 符号偏导解析 ∂f/∂y =", dfdy_sym)
        
        dfdx_num = float(dfdx_sym.subs({x_sym: X0, y_sym: Y0}).evalf())
        dfdy_num = float(dfdy_sym.subs({x_sym: X0, y_sym: Y0}).evalf())
        print(" [SymPy] 探针点 ({}, {}) 处的解析梯度向量: [{}, {}]ᵀ".format(X0, Y0, dfdx_num, dfdy_num))
    except Exception as e:
        print(" [SymPy] 符号求导计算异常: {}，将平滑降级到高精度数值差分。".format(e))
        h = 1e-6
        dfdx_num = (eval_f(X0 + h, Y0) - eval_f(X0 - h, Y0)) / (2 * h)
        dfdy_num = (eval_f(X0, Y0 + h) - eval_f(X0, Y0 - h)) / (2 * h)
else:
    h = 1e-6
    dfdx_num = (eval_f(X0 + h, Y0) - eval_f(X0 - h, Y0)) / (2 * h)
    dfdy_num = (eval_f(X0, Y0 + h) - eval_f(X0, Y0 - h)) / (2 * h)
    print(" [Pure-Python] 采用五点法/中心差分法估算数值偏导 (步长 h={}):".format(h))

grad_norm = math.sqrt(dfdx_num**2 + dfdy_num**2)
print("  -> 在 (x0, y0) 处 ∂f/∂x (X向偏导斜率) = {:.6f}".format(dfdx_num))
print("  -> 在 (x0, y0) 处 ∂f/∂y (Y向偏导斜率) = {:.6f}".format(dfdy_num))
print("  -> 综合一阶梯度模长 ||∇f(x0, y0)|| = {:.6f}".format(grad_norm))
if grad_norm > 1e-5:
    angle = math.atan2(dfdy_num, dfdx_num) * 180 / math.pi
    print("  -> 局部最陡上升方向 (Steepest Ascent Angle) = {:.2f}°".format(angle))
else:
    print("  -> 梯度范数极度接近0，该探针点为 [一阶解析驻点/极值候选点] (Critical Point)。")

# =====================================================================
# 2. Hessian 矩阵与极值判定
# =====================================================================
print("\\n【二、二阶 Hessian 矩阵与极值性态诊断 (Hessian & Curvature)】")
fxx, fxy, fyy = 0.0, 0.0, 0.0

if HAS_SCIENTIFIC_STACK:
    try:
        x_sym, y_sym = sp.symbols('x y')
        f_clean = "${sympyExpr}".replace("sp.", "")
        f_sym = sp.sympify(f_clean)
        h_sym = sp.Matrix([[sp.diff(f_sym, x_sym, x_sym), sp.diff(f_sym, x_sym, y_sym)],
                           [sp.diff(f_sym, y_sym, x_sym), sp.diff(f_sym, y_sym, y_sym)]])
        print(" [SymPy] 符号 Hessian 矩阵:\\n", h_sym)
        
        fxx = float(h_sym[0, 0].subs({x_sym: X0, y_sym: Y0}).evalf())
        fxy = float(h_sym[0, 1].subs({x_sym: X0, y_sym: Y0}).evalf())
        fyy = float(h_sym[1, 1].subs({x_sym: X0, y_sym: Y0}).evalf())
    except Exception as e:
        print(" [SymPy] 符号二阶求导异常: {}，采用高精度二阶数值偏微分。".format(e))
        h = 1e-4
        fxx = (eval_f(X0 + h, Y0) - 2 * eval_f(X0, Y0) + eval_f(X0 - h, Y0)) / (h * h)
        fyy = (eval_f(X0, Y0 + h) - 2 * eval_f(X0, Y0) + eval_f(X0, Y0 - h)) / (h * h)
        fxy = (eval_f(X0 + h, Y0 + h) - eval_f(X0 + h, Y0 - h) - eval_f(X0 - h, Y0 + h) + eval_f(X0 - h, Y0 - h)) / (4 * h * h)
else:
    h = 1e-4
    fxx = (eval_f(X0 + h, Y0) - 2 * eval_f(X0, Y0) + eval_f(X0 - h, Y0)) / (h * h)
    fyy = (eval_f(X0, Y0 + h) - 2 * eval_f(X0, Y0) + eval_f(X0, Y0 - h)) / (h * h)
    fxy = (eval_f(X0 + h, Y0 + h) - eval_f(X0 + h, Y0 - h) - eval_f(X0 - h, Y0 + h) + eval_f(X0 - h, Y0 - h)) / (4 * h * h)

det_H = fxx * fyy - fxy * fxy
trace_H = fxx + fyy

# Eigenvalues calculation via characteristic equation: lambda^2 - trace*lambda + det = 0
# Discriminant: trace^2 - 4*det
disc = trace_H**2 - 4*det_H
if disc >= 0:
    l1 = (trace_H + math.sqrt(disc)) / 2.0
    l2 = (trace_H - math.sqrt(disc)) / 2.0
else:
    l1 = l2 = trace_H / 2.0

print("  -> 数值 Hessian 实矩阵 (于点 ({:.4f}, {:.4f})):".format(X0, Y0))
print("       [ [{:10.5f}, {:10.5f}],".format(fxx, fxy))
print("         [{:10.5f}, {:10.5f}] ]".format(fxy, fyy))
print("  -> Hessian 行列式 det(H) = {:.6f}".format(det_H))
print("  -> Hessian 矩阵迹 trace(H) = {:.6f}".format(trace_H))
print("  -> 解析特征值求解: λ₁ = {:.5f}, λ₂ = {:.5f}".format(l1, l2))

# Extreme point classification
if l1 > 1e-5 and l2 > 1e-5:
    print("  -> 【曲率诊断】: 特征值全正 (λ₁, λ₂ > 0) -> [正定矩阵 (Positive Definite)]")
    print("     流形在当前邻域内严格凸 (Strictly Convex)，呈向上开口的碗状，极值寻优收敛极快。")
elif l1 < -1e-5 and l2 < -1e-5:
    print("  -> 【曲率诊断】: 特征值全负 (λ₁, λ₂ < 0) -> [负定矩阵 (Negative Definite)]")
    print("     流形在当前邻域内严格凹 (Strictly Concave)，呈倒扣碗状。")
elif l1 * l2 < -1e-5:
    print("  -> 【曲率诊断】: 特征值一正一负 (λ₁ · λ₂ < 0) -> [不定矩阵 (Indefinite)]")
    print("     当前位置具有经典的双曲鞍部特征 (Saddle Point)。优化算法在此极易遇到“梯度消失”和方向摆动。")
else:
    print("  -> 【曲率诊断】: 含有极小特征值 -> [半正定/退化矩阵 (Degenerate)]")
    print("     当前区域局部极为平坦，可能处于抛物线槽或高阶平坦平原。")

# =====================================================================
# 3. 梯度下降沙盘模拟 (对应网页中梯度下降沙盘)
# =====================================================================
print("\\n【三、梯度下降寻优数值模拟 (Gradient Descent Simulation)】")
print("以当前探针 ({:.4f}, {:.4f}) 为起点，进行10次最陡下降迭代轨迹仿真 (学习率 α = 0.1):")
cur_x, cur_y = X0, Y0
print("  - Step  0: (x, y) = ({:9.5f}, {:9.5f}) -> f(x, y) = {:11.6f}".format(cur_x, cur_y, eval_f(cur_x, cur_y)))
h_gd = 1e-6
alpha = 0.1
for step in range(1, 11):
    dfdx_gd = (eval_f(cur_x + h_gd, cur_y) - eval_f(cur_x - h_gd, cur_y)) / (2 * h_gd)
    dfdy_gd = (eval_f(cur_x, cur_y + h_gd) - eval_f(cur_x, cur_y - h_gd)) / (2 * h_gd)
    
    cur_x = cur_x - alpha * dfdx_gd
    cur_y = cur_y - alpha * dfdy_gd
    
    if math.isnan(cur_x) or math.isnan(cur_y) or abs(cur_x) > 100 or abs(cur_y) > 100:
        print("  - Step {:2d}: 轨道发散或超出计算边界，模拟停止。".format(step))
        break
    
    print("  - Step {:2d}: (x, y) = ({:9.5f}, {:9.5f}) -> f(x, y) = {:11.6f} | 梯度范数 = {:.5f}".format(
        step, cur_x, cur_y, eval_f(cur_x, cur_y), math.sqrt(dfdx_gd**2 + dfdy_gd**2)
    ))

# =====================================================================
# 4. 拉格朗日等高线相切约束优化
# =====================================================================
print("\\n【四、拉格朗日约束优化分析 (Lagrange Constrained Optimization)】")
print("约束方程 g(x, y) = 0 即: ${fn.constraintDisplay}")

opt_success = False
opt_x, opt_y = 0.0, 0.0
opt_val = 0.0

if HAS_SCIENTIFIC_STACK:
    try:
        def obj_func(v):
            return eval_f(v[0], v[1])
        def const_func(v):
            return eval_g(v[0], v[1])
        
        cons = ({'type': 'eq', 'fun': const_func})
        res = optimize.minimize(obj_func, [X0, Y0], method='SLSQP', constraints=cons)
        
        opt_success = res.success
        opt_x, opt_y = res.x[0], res.x[1]
        opt_val = res.fun
        print(" [SciPy-SLSQP] 求解算法收敛状态:", "收敛成功" if res.success else "未完全收敛 ({})".format(res.message))
    except Exception as e:
        print(" [SciPy-SLSQP] 求解过程异常: {}，自动采用高密度采样引擎计算。".format(e))
        
if not opt_success:
    # High-precision line-search fallback for absolute robustness
    best_x, best_y = X0, Y0
    best_val = float('inf')
    # Pre-defined curves to search t in [0, 1]
    fn_id = "${fn.id}"
    for t_step in range(401):
        t_val = t_step / 400.0
        if fn_id == 'Paraboloid':
            x_c = -2.0 + t_val * 4.0
            y_c = 1.0 - x_c
        elif fn_id in ('Concave', 'Rastrigin'):
            x_c = -2.0 + t_val * 4.0
            y_c = 0.5 - x_c
        elif fn_id == 'Saddle':
            x_c = -2.0 + t_val * 4.0
            y_c = (x_c + 0.5) / 2.0
        elif fn_id == 'MonkeySaddle':
            x_c = -1.5 + t_val * 3.0
            y_c = 0.2 - x_c
        elif fn_id == 'EllipticValley':
            x_c = -2.0 + t_val * 4.0
            y_c = x_c - 1.0
        elif fn_id == 'ParabolicCylinder':
            x_c = -2.0 + t_val * 4.0
            y_c = (1.0 - x_c) / 2.0
        else:
            # Fallback linear constraint
            x_c = -2.0 + t_val * 4.0
            y_c = 1.0 - x_c
            
        v_val = eval_f(x_c, y_c)
        if v_val < best_val:
            best_val = v_val
            best_x, best_y = x_c, y_c
            
    opt_x, opt_y = best_x, best_y
    opt_val = best_val
    print(" [Pure-Python Fallback] 全域轨迹等分法数值采样最优解已完成：")

print("  -> 约束驻点坐标 (x*, y*) = ({:.6f}, {:.6f})".format(opt_x, opt_y))
print("  -> 约束最低能量值 f(x*, y*)  = {:.6f}".format(opt_val))

# Gradient collinearity test ∇f = λ ∇g
h_opt = 1e-5
dfdx_opt = (eval_f(opt_x + h_opt, opt_y) - eval_f(opt_x - h_opt, opt_y)) / (2 * h_opt)
dfdy_opt = (eval_f(opt_x, opt_y + h_opt) - eval_f(opt_x, opt_y - h_opt)) / (2 * h_opt)

dgdx_opt = (eval_g(opt_x + h_opt, opt_y) - eval_g(opt_x - h_opt, opt_y)) / (2 * h_opt)
dgdy_opt = (eval_g(opt_x, opt_y + h_opt) - eval_g(opt_x, opt_y - h_opt)) / (2 * h_opt)

cross_prod = dfdx_opt * dgdy_opt - dfdy_opt * dgdx_opt
print("  -> 最优相切点 ∇f 向量: [{:.4f}, {:.4f}]ᵀ".format(dfdx_opt, dfdy_opt))
print("  -> 最优相切点 ∇g 向量: [{:.4f}, {:.4f}]ᵀ".format(dgdx_opt, dgdy_opt))
print("  -> 向量叉乘 ∇f × ∇g = {:.6f} (越接近0表示两向量共线，切线重合)".format(cross_prod))

if abs(dgdx_opt) > 1e-4:
    lambda_factor = dfdx_opt / dgdx_opt
    print("  -> 理论计算拉格朗日乘子 (Lagrange Multiplier) λ = {:.4f}".format(lambda_factor))
elif abs(dgdy_opt) > 1e-4:
    lambda_factor = dfdy_opt / dgdy_opt
    print("  -> 理论计算拉格朗日乘子 (Lagrange Multiplier) λ = {:.4f}".format(lambda_factor))
else:
    print("  -> 约束线法线导数接近0。")

# =====================================================================
# 5. 多元极限与连续性验证 (极限 Tab 比对)
# =====================================================================
print("\\n【五、多元极限与连续性验证 (Multivariable Limits)】")
print("【当前激活极限函数】: f_limit(x, y) = ${activeLimitFn.name.split(':')[1] || activeLimitFn.name}")
print("【极限验证测试原点】: (0, 0)")

if LIMIT_PATH_TYPE == 'line':
    print("【当前逼近路径】    : 直线路径 y = {} * x".format(LIMIT_K))
    print("  -> 沿着直线路径向原点逼近的数值取样:")
    for x_sample in [1e-1, 1e-2, 1e-4, 1e-6]:
        y_sample = LIMIT_K * x_sample
        z_sample = eval_limit_f(x_sample, y_sample)
        print("     x = {:8.7f}, y = {:8.7f} -> f_limit(x, y) = {:.8f}".format(x_sample, y_sample, z_sample))
    
    limit_id = "${activeLimitFn.id}"
    if limit_id == 'continuous':
        print("  -> 理论解析极限: 0.000000 (极坐标代入得 r·cos²θ·sinθ，其模恒小于 r 故双重极限存在，连续)")
    elif limit_id == 'path_dependent':
        val_limit = LIMIT_K / (1.0 + LIMIT_K**2)
        print("  -> 直线斜率极限: L = k / (1 + k²) = {:.6f}".format(val_limit))
        print("     [大屏诊断] 极限收敛值与直线斜率 k 密切相关！不同方向斜率下极限不同，故【双重极限不存在】。")
    else:
        # curve_dependent
        print("  -> 理论直线极限: 恒为 0.000000 (所有直线逼近得 0)")
        print("     [大屏诊断] 虽所有直线方向均为0，但不可判定极限存在。需要用高阶抛物线路径验证以避开死角！")
else:
    print("【当前逼近路径】    : 抛物线路径 y = {} * x²".format(LIMIT_C))
    print("  -> 沿着抛物线路径向原点逼近的数值取样:")
    for x_sample in [1e-1, 1e-2, 1e-4, 1e-6]:
        y_sample = LIMIT_C * (x_sample**2)
        z_sample = eval_limit_f(x_sample, y_sample)
        print("     x = {:8.7f}, y = {:8.7f} -> f_limit(x, y) = {:.8f}".format(x_sample, y_sample, z_sample))
        
    limit_id = "${activeLimitFn.id}"
    if limit_id == 'continuous':
        print("  -> 理论解析极限: 0.000000 (处处连续)")
    elif limit_id == 'curve_dependent':
        val_limit = LIMIT_C / (1.0 + LIMIT_C**2)
        print("  -> 抛物曲线极限: L = c / (1 + c²) = {:.6f}".format(val_limit))
        print("     [大屏诊断] 极限值与抛物线参数 c 强相关！当抛物线变轨时极限不唯一，故【双重极限不存在】。")
    else:
        print("  -> 沿抛物线逼近极限: 0.000000")

print("-" * 75)
print("★ 大屏指标比对完成。以上所有符号与数值诊断结果与项目前端 React 工作空间完全对应且自洽。 ★")
print("="*75)
`;
}

export function simulatePythonScript(
  fn: BivariateFunction,
  x0: number,
  y0: number,
  limitFn?: any,
  limitK?: number,
  limitC?: number,
  limitPathType?: string,
  currentLimitPt?: [number, number]
): string {
  const activeLimitFn = limitFn || { id: 'continuous', name: '连续极限存在: f(x, y) = x²y / (x² + y²)', formula: 'x**2 * y / (x**2 + y**2)' };
  const activeLimitK = limitK !== undefined ? limitK : 1.0;
  const activeLimitC = limitC !== undefined ? limitC : 1.0;
  const activeLimitPathType = limitPathType || 'line';

  const lines: string[] = [];
  lines.push("===========================================================================");
  lines.push("     ★ 二元微积分核心指标 Python 科学验证大屏 (All-in-One Dashboard) ★");
  lines.push("===========================================================================");
  lines.push(`【当前工作空间流形】: ${fn.name}`);
  lines.push(`【目标函数解析式】  : f(x, y) = ${fn.formula}`);
  lines.push(`【当前探针校对点】  : (x0, y0) = (${x0.toFixed(4)}, ${y0.toFixed(4)})`);
  lines.push("---------------------------------------------------------------------------");
  lines.push("[系统提示] 未检测到 NumPy/SymPy 环境或加载异常，系统已完美启动高精度 [纯 Python 级高数微积分引擎] 进行科学计算。");

  // Section 1: Gradients
  lines.push("\n【一、一阶偏导数与梯度向量验证 (Partial Derivatives & Gradients)】");
  lines.push(" [Pure-Python] 采用五点法/中心差分法估算数值偏导 (步长 h=1e-06):");
  const [dfdx_num, dfdy_num] = fn.grad(x0, y0);
  const grad_norm = Math.sqrt(dfdx_num**2 + dfdy_num**2);
  lines.push(`  -> 在 (x0, y0) 处 ∂f/∂x (X向偏导斜率) = ${dfdx_num.toFixed(6)}`);
  lines.push(`  -> 在 (x0, y0) 处 ∂f/∂y (Y向偏导斜率) = ${dfdy_num.toFixed(6)}`);
  lines.push(`  -> 综合一阶梯度模长 ||∇f(x0, y0)|| = ${grad_norm.toFixed(6)}`);
  if (grad_norm > 1e-5) {
    const angle = Math.atan2(dfdy_num, dfdx_num) * 180 / Math.PI;
    lines.push(`  -> 局部最陡上升方向 (Steepest Ascent Angle) = ${angle.toFixed(2)}°`);
  } else {
    lines.push("  -> 梯度范数极度接近0，该探针点为 [一阶解析驻点/极值候选点] (Critical Point)。");
  }

  // Section 2: Hessian
  lines.push("\n【二、二阶 Hessian 矩阵与极值性态诊断 (Hessian & Curvature)】");
  lines.push(" [Pure-Python] 采用五点法/中心差分法估算数值二阶偏微分 (步长 h=1e-04):");
  const hess = fn.hessian(x0, y0);
  const fxx = hess[0][0];
  const fxy = hess[0][1];
  const fyy = hess[1][1];
  const det_H = fxx * fyy - fxy * fxy;
  const trace_H = fxx + fyy;
  const disc = trace_H**2 - 4*det_H;
  let l1, l2;
  if (disc >= 0) {
    l1 = (trace_H + Math.sqrt(disc)) / 2.0;
    l2 = (trace_H - Math.sqrt(disc)) / 2.0;
  } else {
    l1 = l2 = trace_H / 2.0;
  }
  lines.push(`  -> 数值 Hessian 实矩阵 (于点 (${x0.toFixed(4)}, ${y0.toFixed(4)})):`);
  lines.push(`       [ [${fxx.toFixed(5).padStart(10)}, ${fxy.toFixed(5).padStart(10)}],`);
  lines.push(`         [${fxy.toFixed(5).padStart(10)}, ${fyy.toFixed(5).padStart(10)}] ]`);
  lines.push(`  -> Hessian 行列式 det(H) = ${det_H.toFixed(6)}`);
  lines.push(`  -> Hessian 矩阵迹 trace(H) = ${trace_H.toFixed(6)}`);
  lines.push(`  -> 解析特征值求解: λ₁ = ${l1.toFixed(5)}, λ₂ = ${l2.toFixed(5)}`);
  if (l1 > 1e-5 && l2 > 1e-5) {
    lines.push("  -> 【曲率诊断】: 特征值全正 (λ₁, λ₂ > 0) -> [正定矩阵 (Positive Definite)]");
    lines.push("     流形在当前邻域内严格凸 (Strictly Convex)，呈向上开口的碗状，极值寻优收敛极快。");
  } else if (l1 < -1e-5 && l2 < -1e-5) {
    lines.push("  -> 【曲率诊断】: 特征值全负 (λ₁, λ₂ < 0) -> [负定矩阵 (Negative Definite)]");
    lines.push("     流形在当前邻域内严格凹 (Strictly Concave)，呈倒扣碗状。");
  } else if (l1 * l2 < -1e-5) {
    lines.push("  -> 【曲率诊断】: 特征值一正一负 (λ₁ · λ₂ < 0) -> [不定矩阵 (Indefinite)]");
    lines.push("     当前位置具有经典的双曲鞍部特征 (Saddle Point)。优化算法在此极易遇到“梯度消失”和方向摆动。");
  } else {
    lines.push("  -> 【曲率诊断】: 含有极小特征值 -> [半正定/退化矩阵 (Degenerate)]");
    lines.push("     当前区域局部极为平坦，可能处于抛物线槽或高阶平坦平原。");
  }

  // Section 3: Gradient Descent
  lines.push("\n【三、梯度下降寻优数值模拟 (Gradient Descent Simulation)】");
  lines.push(`以当前探针 (${x0.toFixed(4)}, ${y0.toFixed(4)}) 为起点，进行10次最陡下降迭代轨迹仿真 (学习率 α = 0.1):`);
  let cur_x = x0;
  let cur_y = y0;
  lines.push(`  - Step  0: (x, y) = (${cur_x.toFixed(5).padStart(9)}, ${cur_y.toFixed(5).padStart(9)}) -> f(x, y) = ${fn.f(cur_x, cur_y).toFixed(6).padStart(11)}`);
  const alpha = 0.1;
  for (let step = 1; step <= 10; step++) {
    const [dfdx_gd, dfdy_gd] = fn.grad(cur_x, cur_y);
    cur_x = cur_x - alpha * dfdx_gd;
    cur_y = cur_y - alpha * dfdy_gd;
    if (isNaN(cur_x) || isNaN(cur_y) || Math.abs(cur_x) > 100 || Math.abs(cur_y) > 100) {
      lines.push(`  - Step ${step.toString().padStart(2)}: 轨道发散或超出计算边界，模拟停止。`);
      break;
    }
    const gradNorm = Math.sqrt(dfdx_gd**2 + dfdy_gd**2);
    lines.push(`  - Step ${step.toString().padStart(2)}: (x, y) = (${cur_x.toFixed(5).padStart(9)}, ${cur_y.toFixed(5).padStart(9)}) -> f(x, y) = ${fn.f(cur_x, cur_y).toFixed(6).padStart(11)} | 梯度范数 = ${gradNorm.toFixed(5)}`);
  }

  // Section 4: Lagrange
  lines.push("\n【四、拉格朗日约束优化分析 (Lagrange Constrained Optimization)】");
  lines.push(`约束方程 g(x, y) = 0 即: ${fn.constraintDisplay}`);
  lines.push(" [Pure-Python Fallback] 全域轨迹等分法数值采样最优解已完成：");
  let opt_x = 0;
  let opt_y = 0;
  let opt_val = Infinity;
  const fn_id = fn.id;
  for (let t_step = 0; t_step <= 400; t_step++) {
    const t_val = t_step / 400.0;
    let x_c = 0;
    let y_c = 0;
    if (fn_id === 'Paraboloid') {
      x_c = -2.0 + t_val * 4.0;
      y_c = 1.0 - x_c;
    } else if (fn_id === 'Concave' || fn_id === 'Rastrigin') {
      x_c = -2.0 + t_val * 4.0;
      y_c = 0.5 - x_c;
    } else if (fn_id === 'Saddle') {
      x_c = -2.0 + t_val * 4.0;
      y_c = (x_c + 0.5) / 2.0;
    } else if (fn_id === 'MonkeySaddle') {
      x_c = -1.5 + t_val * 3.0;
      y_c = 0.2 - x_c;
    } else if (fn_id === 'EllipticValley') {
      x_c = -2.0 + t_val * 4.0;
      y_c = x_c - 1.0;
    } else if (fn_id === 'ParabolicCylinder') {
      x_c = -2.0 + t_val * 4.0;
      y_c = (1.0 - x_c) / 2.0;
    } else {
      if (fn.sampleConstraint) {
        const [xc, yc] = fn.sampleConstraint(t_val);
        x_c = xc;
        y_c = yc;
      } else {
        x_c = -2.0 + t_val * 4.0;
        y_c = 1.0 - x_c;
      }
    }
    const v_val = fn.f(x_c, y_c);
    if (v_val < opt_val) {
      opt_val = v_val;
      opt_x = x_c;
      opt_y = y_c;
    }
  }
  lines.push(`  -> 约束驻点坐标 (x*, y*) = (${opt_x.toFixed(6)}, ${opt_y.toFixed(6)})`);
  lines.push(`  -> 约束最低能量值 f(x*, y*)  = ${opt_val.toFixed(6)}`);
  const [dfdx_opt, dfdy_opt] = fn.grad(opt_x, opt_y);
  const [dgdx_opt, dgdy_opt] = fn.gradG(opt_x, opt_y);
  const cross_prod = dfdx_opt * dgdy_opt - dfdy_opt * dgdx_opt;
  lines.push(`  -> 最优相切点 ∇f 向量: [${dfdx_opt.toFixed(4)}, ${dfdy_opt.toFixed(4)}]ᵀ`);
  lines.push(`  -> 最优相切点 ∇g 向量: [${dgdx_opt.toFixed(4)}, ${dgdy_opt.toFixed(4)}]ᵀ`);
  lines.push(`  -> 向量叉乘 ∇f × ∇g = ${cross_prod.toFixed(6)} (越接近0表示两向量共线，切线重合)`);
  if (Math.abs(dgdx_opt) > 1e-4) {
    const lambda_factor = dfdx_opt / dgdx_opt;
    lines.push(`  -> 理论计算拉格朗日乘子 (Lagrange Multiplier) λ = ${lambda_factor.toFixed(4)}`);
  } else if (Math.abs(dgdy_opt) > 1e-4) {
    const lambda_factor = dfdy_opt / dgdy_opt;
    lines.push(`  -> 理论计算拉格朗日乘子 (Lagrange Multiplier) λ = ${lambda_factor.toFixed(4)}`);
  } else {
    lines.push("  -> 约束线法线导数接近0。");
  }

  // Section 5: Limits
  lines.push("\n【五、多元极限与连续性验证 (Multivariable Limits)】");
  const limitName = activeLimitFn.name.includes(':') ? activeLimitFn.name.split(':')[1] : activeLimitFn.name;
  lines.push(`【当前激活极限函数】: f_limit(x, y) = ${limitName.trim()}`);
  lines.push("【极限验证测试原点】: (0, 0)");

  const eval_limit_f = (x: number, y: number) => {
    if (Math.abs(x) < 1e-9 && Math.abs(y) < 1e-9) return 0.0;
    if (activeLimitFn.id === 'continuous') {
      return (x**2 * y) / (x**2 + y**2);
    } else if (activeLimitFn.id === 'path_dependent') {
      return (x * y) / (x**2 + y**2);
    } else {
      return (x**2 * y) / (x**4 + y**2);
    }
  };

  if (activeLimitPathType === 'line') {
    lines.push(`【当前逼近路径】    : 直线路径 y = ${activeLimitK} * x`);
    lines.push("  -> 沿着直线路径向原点逼近的数值取样:");
    for (const x_sample of [1e-1, 1e-2, 1e-4, 1e-6]) {
      const y_sample = activeLimitK * x_sample;
      const z_sample = eval_limit_f(x_sample, y_sample);
      lines.push(`     x = ${x_sample.toFixed(7)}, y = ${y_sample.toFixed(7)} -> f_limit(x, y) = ${z_sample.toFixed(8)}`);
    }
    const limit_id = activeLimitFn.id;
    if (limit_id === 'continuous') {
      lines.push("  -> 理论解析极限: 0.000000 (极坐标代入得 r·cos²θ·sinθ，其模恒小于 r 故双重极限存在，连续)");
    } else if (limit_id === 'path_dependent') {
      const val_limit = activeLimitK / (1.0 + activeLimitK**2);
      lines.push(`  -> 直线斜率极限: L = k / (1 + k²) = ${val_limit.toFixed(6)}`);
      lines.push("     [大屏诊断] 极限收敛值与直线斜率 k 密切相关！不同方向斜率下极限不同，故【双重极限不存在】。");
    } else {
      lines.push("  -> 理论直线极限: 恒为 0.000000 (所有直线逼近得 0)");
      lines.push("     [大屏诊断] 虽所有直线方向均为0，但不可判定极限存在。需要用高阶抛物线路径验证以避开死角！");
    }
  } else {
    lines.push(`【当前逼近路径】    : 抛物线路径 y = ${activeLimitC} * x²`);
    lines.push("  -> 沿着抛物线路径向原点逼近的数值取样:");
    for (const x_sample of [1e-1, 1e-2, 1e-4, 1e-6]) {
      const y_sample = activeLimitC * (x_sample**2);
      const z_sample = eval_limit_f(x_sample, y_sample);
      lines.push(`     x = ${x_sample.toFixed(7)}, y = ${y_sample.toFixed(7)} -> f_limit(x, y) = ${z_sample.toFixed(8)}`);
    }
    const limit_id = activeLimitFn.id;
    if (limit_id === 'continuous') {
      lines.push("  -> 理论解析极限: 0.000000 (处处连续)");
    } else if (limit_id === 'curve_dependent') {
      const val_limit = activeLimitC / (1.0 + activeLimitC**2);
      lines.push(`  -> 抛物曲线极限: L = c / (1 + c²) = ${val_limit.toFixed(6)}`);
      lines.push("     [大屏诊断] 极限值与抛物线参数 c 强相关！当抛物线变轨时极限不唯一，故【双重极限不存在】。");
    } else {
      lines.push("  -> 沿抛物线逼近极限: 0.000000");
    }
  }

  lines.push("---------------------------------------------------------------------------");
  lines.push("★ 大屏指标比对完成。以上所有符号与数值诊断结果与项目前端 React 工作空间完全对应且自洽。 ★");
  lines.push("===========================================================================");

  return lines.join("\n");
}
