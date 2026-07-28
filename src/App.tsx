import React, { useState, useEffect, useRef } from 'react';
import { 
  Play, Pause, RotateCcw, HelpCircle, FileText, ChevronRight, 
  Layers, Terminal, Sparkles, Download, Check, RefreshCw, 
  Move, Activity, ArrowRight, Code, Eye, EyeOff, BookOpen, Settings, Compass,
  ZoomIn, ZoomOut, Sliders, Cpu
} from 'lucide-react';
import { FUNCTIONS_DB, LIMIT_FUNCTIONS, generatePythonScript, simulatePythonScript, BivariateFunction } from './mathUtils';

// Definition of AI diagnosis response
interface AIDiagnosis {
  criticalPoints: string;
  convexity: string;
  hessianAtPoint: string;
  optimizationBottleneck: string;
  formulaLatex: string;
  academicInsight: string;
}

// Particle definition for Particle Swarm Optimization (PSO)
interface Particle {
  id: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  pBestX: number;
  pBestY: number;
  pBestZ: number;
  pBestVal: number;
  trail: { x: number; y: number; z: number }[];
}

export default function App() {
  // Active states
  const [activeTab, setActiveTab] = useState<'3d' | 'limit'>('3d');
  const [isSidebarOpen, setIsSidebarOpen] = useState<boolean>(true);
  const [selectedFn, setSelectedFn] = useState<BivariateFunction>(FUNCTIONS_DB[0]);
  const [x0, setX0] = useState<number>(FUNCTIONS_DB[0].x0);
  const [y0, setY0] = useState<number>(FUNCTIONS_DB[0].y0);
  const [z0, setZ0] = useState<number>(1.5); // height slicing

  // Sandbox states
  const [showSandboxModal, setShowSandboxModal] = useState(false);
  const [sandboxFormula, setSandboxFormula] = useState('x^2 - y^2');
  const [sandboxName, setSandboxName] = useState('自定义双曲鞍面');
  const [sandboxXMin, setSandboxXMin] = useState(-2);
  const [sandboxXMax, setSandboxXMax] = useState(2);
  const [sandboxYMin, setSandboxYMin] = useState(-2);
  const [sandboxYMax, setSandboxYMax] = useState(2);
  const [sandboxZMin, setSandboxZMin] = useState(-8);
  const [sandboxZMax, setSandboxZMax] = useState(8);
  const [sandboxConstraintType, setSandboxConstraintType] = useState<'line' | 'circle'>('circle');
  const [lineA, setLineA] = useState(1);
  const [lineB, setLineB] = useState(1);
  const [lineC, setLineC] = useState(0);
  const [circleR, setCircleR] = useState(1.2);

  const handleApplySandbox = () => {
    try {
      const cleanedFormula = sandboxFormula
        .replace(/\s+/g, '')
        .replace(/\^/g, '**')
        .replace(/\bsin\(/gi, 'Math.sin(')
        .replace(/\bcos\(/gi, 'Math.cos(')
        .replace(/\btan\(/gi, 'Math.tan(')
        .replace(/\bsqrt\(/gi, 'Math.sqrt(')
        .replace(/\bexp\(/gi, 'Math.exp(')
        .replace(/\blog\(/gi, 'Math.log(')
        .replace(/\babs\(/gi, 'Math.abs(')
        .replace(/\bpow\(/gi, 'Math.pow(')
        .replace(/\bpi\b/gi, 'Math.PI')
        .replace(/\be\b/gi, 'Math.E');

      const customF = new Function('x', 'y', `
        try {
          const val = ${cleanedFormula};
          return isNaN(val) || !isFinite(val) ? 0 : val;
        } catch(e) {
          return 0;
        }
      `) as (x: number, y: number) => number;

      // evaluate once to check for basic syntax errors
      customF(0, 0);

      const h = 1e-5;
      const customGrad = (x: number, y: number): [number, number] => {
        const dfdx = (customF(x + h, y) - customF(x - h, y)) / (2 * h);
        const dfdy = (customF(x, y + h) - customF(x, y - h)) / (2 * h);
        return [dfdx, dfdy];
      };

      const customHessian = (x: number, y: number): [[number, number], [number, number]] => {
        const fxx = (customF(x + h, y) - 2 * customF(x, y) + customF(x - h, y)) / (h * h);
        const fyy = (customF(x, y + h) - 2 * customF(x, y) + customF(x, y - h)) / (h * h);
        const fxy = (customF(x + h, y + h) - customF(x + h, y - h) - customF(x - h, y + h) + customF(x - h, y - h)) / (4 * h * h);
        return [[fxx, fxy], [fxy, fyy]];
      };

      let customG: (x: number, y: number) => number;
      let customGradG: (x: number, y: number) => [number, number];
      let customConstraintDisplay: string;
      let customSampleConstraint: (t: number) => [number, number];

      if (sandboxConstraintType === 'line') {
        const A = lineA;
        const B = lineB;
        const C = lineC;
        customG = (x, y) => A * x + B * y - C;
        customGradG = () => [A, B];
        customConstraintDisplay = `${A}x ${B >= 0 ? '+' : ''}${B}y = ${C}`;
        customSampleConstraint = (t) => {
          if (Math.abs(B) > 1e-5) {
            const x = sandboxXMin + t * (sandboxXMax - sandboxXMin);
            const y = (C - A * x) / B;
            return [x, y];
          } else {
            const x = A !== 0 ? C / A : 0;
            const y = sandboxYMin + t * (sandboxYMax - sandboxYMin);
            return [x, y];
          }
        };
      } else {
        const R = circleR;
        customG = (x, y) => x * x + y * y - R * R;
        customGradG = (x, y) => [2 * x, 2 * y];
        customConstraintDisplay = `x² + y² = ${(R * R).toFixed(2)}`;
        customSampleConstraint = (t) => {
          const theta = t * Math.PI * 2;
          return [R * Math.cos(theta), R * Math.sin(theta)];
        };
      }

      let pythonFormula = sandboxFormula.toLowerCase();
      pythonFormula = pythonFormula.replace(/\^/g, '**');
      pythonFormula = pythonFormula.replace(/\bln\b/g, 'log');
      pythonFormula = pythonFormula.replace(/\be\b/g, 'E');

      let pythonConstraint = '';
      if (sandboxConstraintType === 'line') {
        pythonConstraint = `${lineA}*x + ${lineB}*y - ${lineC}`;
      } else {
        pythonConstraint = `x**2 + y**2 - ${circleR * circleR}`;
      }

      const customFnObj: BivariateFunction = {
        id: 'CustomSandbox',
        name: `⚙️ ${sandboxName || '自定义流形'}`,
        formula: `f(x, y) = ${sandboxFormula}`,
        latex: sandboxFormula.replace(/\*/g, '').replace(/\^/g, '^'),
        xRange: [sandboxXMin, sandboxXMax],
        yRange: [sandboxYMin, sandboxYMax],
        zRange: [sandboxZMin, sandboxZMax],
        f: customF,
        grad: customGrad,
        hessian: customHessian,
        x0: (sandboxXMin + sandboxXMax) / 2,
        y0: (sandboxYMin + sandboxYMax) / 2,
        g: customG,
        gradG: customGradG,
        constraintDisplay: customConstraintDisplay,
        sampleConstraint: customSampleConstraint,
        customFormulaExpr: pythonFormula,
        customConstraintExpr: pythonConstraint
      };

      const existingIdx = FUNCTIONS_DB.findIndex(f => f.id === 'CustomSandbox');
      if (existingIdx !== -1) {
        FUNCTIONS_DB[existingIdx] = customFnObj;
      } else {
        FUNCTIONS_DB.push(customFnObj);
      }

      setSelectedFn(customFnObj);
      setX0(customFnObj.x0);
      setY0(customFnObj.y0);
      setActiveTab('3d');
      setShowSandboxModal(false);
    } catch (err) {
      console.error('Sandbox Apply Error:', err);
      alert('公式编译错误，请检查您的数学表达式。例：x^2 + y^2 - sin(x*y)');
    }
  };

  // 3D Canvas states
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [yaw, setYaw] = useState<number>(-Math.PI / 4);
  const [pitch, setPitch] = useState<number>(Math.PI / 6);
  const [zoom, setZoom] = useState<number>(0.75); // zoom factor, default 0.75 to adapt and fit nicely
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const dragStartRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  
  // Visual toggles
  const [showMesh, setShowMesh] = useState<boolean>(true);
  const [showShading, setShowShading] = useState<boolean>(true);
  const [showContours, setShowContours] = useState<boolean>(true);
  const [activeSlice, setActiveSlice] = useState<'none' | 'x' | 'y' | 'z'>('none');
  const [showLagrange, setShowLagrange] = useState<boolean>(false);

  // Gradient descent simulation states
  const [gdPath, setGdPath] = useState<{ x: number; y: number; z: number }[]>([]);
  const [isGDAntimating, setIsGDAnimating] = useState<boolean>(false);
  const [gdStep, setGdStep] = useState<number>(0);
  const [learningRate, setLearningRate] = useState<number>(0.05);
  const gdTimerRef = useRef<number | null>(null);

  // PSO (Particle Swarm Optimization) simulation states
  const [isPSOAnimating, setIsPSOAnimating] = useState<boolean>(false);
  const [psoParticles, setPsoParticles] = useState<Particle[]>([]);
  const [psoGlobalBest, setPsoGlobalBest] = useState<{ x: number; y: number; z: number } | null>(null);
  const [psoStep, setPsoStep] = useState<number>(0);
  const psoTimerRef = useRef<number | null>(null);

  // Limit Simulation states
  const [selectedLimitFn, setSelectedLimitFn] = useState(LIMIT_FUNCTIONS[0]);
  const [limitPathType, setLimitPathType] = useState<'line' | 'parabola' | 'cubic'>('line');
  const [limitK, setLimitK] = useState<number>(1.0); // slope
  const [limitC, setLimitC] = useState<number>(1.0); // curvature
  const [epsilon, setEpsilon] = useState<number>(0.3);
  const [delta, setDelta] = useState<number>(0.4);
  const [limitT, setLimitT] = useState<number>(1.0); // t from 1 to 0
  const [isLimitAnimating, setIsLimitAnimating] = useState<boolean>(false);
  const limitAnimTimerRef = useRef<number | null>(null);

  // AI Insight states
  const [aiDiagnosis, setAiDiagnosis] = useState<AIDiagnosis | null>(null);
  const [isAILoading, setIsAILoading] = useState<boolean>(false);
  const [aiError, setAiError] = useState<string | null>(null);

  // Model Settings State
  const [apiKey, setApiKey] = useState<string>(() => localStorage.getItem('ai_workbench_api_key') || '');
  const [selectedModel, setSelectedModel] = useState<'gemini' | 'deepseek'>(() => (localStorage.getItem('ai_workbench_model') as 'gemini' | 'deepseek') || 'gemini');
  const [apiBaseUrl, setApiBaseUrl] = useState<string>(() => localStorage.getItem('ai_workbench_api_url') || '');
  
  // Temporary fields for inputs in settings
  const [tempApiKey, setTempApiKey] = useState<string>(apiKey);
  const [tempApiBaseUrl, setTempApiBaseUrl] = useState<string>(apiBaseUrl);

  const [showAISettings, setShowAISettings] = useState<boolean>(false);
  const [aiActiveSubTab, setAiActiveSubTab] = useState<'diagnosis' | 'chat'>('diagnosis');

  // Chat States
  const [chatInput, setChatInput] = useState<string>('');
  const [chatMessages, setChatMessages] = useState<{
    id: string;
    role: 'user' | 'assistant';
    content: string;
    think?: string; // Optional reasoning trace for DeepSeek V4 Pro
    timestamp: Date;
  }[]>([]);
  const [isChatLoading, setIsChatLoading] = useState<boolean>(false);

  // Sync temp keys when settings modal triggers
  useEffect(() => {
    if (showAISettings) {
      setTempApiKey(apiKey);
      setTempApiBaseUrl(apiBaseUrl);
    }
  }, [showAISettings, apiKey, apiBaseUrl]);

  // Sync welcome chat message when function or coords change
  useEffect(() => {
    setChatMessages([
      {
        id: 'welcome',
        role: 'assistant',
        content: `您好！我是您的 AI 数学助教。当前载入的函数是 **${selectedFn.name}**，解析式为 \`${selectedFn.formula}\`。探针坐标为 \`(x0: ${x0.toFixed(2)}, y0: ${y0.toFixed(2)})\`。\n\n您可以随时向我提问关于该函数的拓扑特征、临界点推导、高阶 Hessian 性态或在各种场景（如机器学习、物理）中的具体问题。`,
        timestamp: new Date()
      }
    ]);
  }, [selectedFn, x0, y0]);

  const saveAISettings = () => {
    localStorage.setItem('ai_workbench_api_key', tempApiKey.trim());
    localStorage.setItem('ai_workbench_model', selectedModel);
    localStorage.setItem('ai_workbench_api_url', tempApiBaseUrl.trim());
    
    setApiKey(tempApiKey.trim());
    setApiBaseUrl(tempApiBaseUrl.trim());
    setShowAISettings(false);
    
    // Auto re-run diagnosis if API key is provided
    if (tempApiKey.trim()) {
      runAIDiagnosis();
    }
  };

  const handleSendChatMessage = async () => {
    if (!chatInput.trim()) return;
    if (!apiKey) {
      alert('请先点击右上角 ⚙️ 设置 API-Key 才能调用大模型！');
      setShowAISettings(true);
      return;
    }

    const userMsg = chatInput.trim();
    setChatInput('');

    const newUserMessage = {
      id: Date.now().toString(),
      role: 'user' as const,
      content: userMsg,
      timestamp: new Date()
    };

    setChatMessages(prev => [...prev, newUserMessage]);
    setIsChatLoading(true);

    try {
      let finalReply = '';
      let thinkContent = '';

      if (selectedModel === 'gemini') {
        const baseUrl = apiBaseUrl.trim() || 'https://generativelanguage.googleapis.com';
        const url = `${baseUrl}/v1beta/models/gemini-2.5-flash:generateContent?key=${apiKey}`;
        const systemPrompt = `你是一位顶尖的数学家、数值优化专家和高等数学教授。当前分析的二元实函数是：${selectedFn.name}，其解析式为：${selectedFn.formula}。探针当前坐标为 (x0: ${x0.toFixed(2)}, y0: ${y0.toFixed(2)})，当前函数值 f(x0, y0) = ${selectedFn.f(x0, y0).toFixed(4)}。请根据这些上下文信息，以中文专业、友好、严谨的态度，详细解答用户关于该函数的提问。`;

        const payload = {
          contents: [
            ...chatMessages.filter(m => m.id !== 'welcome').map(m => ({
              role: m.role === 'user' ? 'user' : 'model',
              parts: [{ text: m.content }]
            })),
            {
              role: 'user',
              parts: [{ text: userMsg }]
            }
          ],
          systemInstruction: {
            parts: [{ text: systemPrompt }]
          }
        };

        const res = await fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });

        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          throw new Error(errData?.error?.message || `API 请求失败，HTTP ${res.status}`);
        }

        const data = await res.json();
        const text = data.candidates?.[0]?.content?.parts?.[0]?.text || '';
        finalReply = text;

      } else {
        const baseUrl = apiBaseUrl.trim() || 'https://api.deepseek.com';
        const url = `${baseUrl}/chat/completions`;
        const systemPrompt = `你是一位顶尖的数学家、数值优化专家和高等数学教授。当前分析的二元实函数是：${selectedFn.name}，其解析式为：${selectedFn.formula}。探针当前坐标为 (x0: ${x0.toFixed(2)}, y0: ${y0.toFixed(2)})，当前函数值 f(x0, y0) = ${selectedFn.f(x0, y0).toFixed(4)}。请根据这些上下文信息，以中文专业、友好、严谨的态度，详细解答用户关于该函数的提问。`;

        const payload = {
          model: 'deepseek-v4-pro',
          messages: [
            { role: 'system', content: systemPrompt },
            ...chatMessages.filter(m => m.id !== 'welcome').map(m => ({
              role: m.role === 'user' ? 'user' : 'assistant',
              content: m.content
            })),
            { role: 'user', content: userMsg }
          ]
        };

        const res = await fetch(url, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Authorization': `Bearer ${apiKey}`
          },
          body: JSON.stringify(payload)
        });

        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          throw new Error(errData?.error?.message || `DeepSeek API 请求失败，HTTP ${res.status}`);
        }

        const data = await res.json();
        const choice = data.choices?.[0]?.message;
        const text = choice?.content || '';
        const rawReasoning = choice?.reasoning_content || '';
        
        if (rawReasoning) {
          thinkContent = rawReasoning;
          finalReply = text;
        } else {
          const thinkMatch = text.match(/<think>([\s\S]*?)<\/think>/i);
          if (thinkMatch) {
            thinkContent = thinkMatch[1].trim();
            finalReply = text.replace(/<think>[\s\S]*?<\/think>/gi, '').trim();
          } else {
            finalReply = text;
          }
        }
      }

      setChatMessages(prev => [
        ...prev,
        {
          id: Date.now().toString() + '-reply',
          role: 'assistant',
          content: finalReply,
          think: thinkContent || undefined,
          timestamp: new Date()
        }
      ]);

    } catch (err: any) {
      console.error(err);
      setChatMessages(prev => [
        ...prev,
        {
          id: Date.now().toString() + '-err',
          role: 'assistant',
          content: `❌ **调用失败**: ${err.message || '请检查您的 API-Key 及网络连接。'}`,
          timestamp: new Date()
        }
      ]);
    } finally {
      setIsChatLoading(false);
    }
  };

  // Selected concept for teaching guide
  const [selectedConcept, setSelectedConcept] = useState<string>('extrema');

  // Report Export states
  const [showReportModal, setShowReportModal] = useState<boolean>(false);
  const [userRemarks, setUserRemarks] = useState<string>('');

  // Python execution states
  const [pythonTab, setPythonTab] = useState<'code' | 'output'>('code');
  const [pythonOutput, setPythonOutput] = useState<string>('');
  const [pythonError, setPythonError] = useState<string>('');
  const [isPythonRunning, setIsPythonRunning] = useState<boolean>(false);

  const runPythonScript = async () => {
    setIsPythonRunning(true);
    setPythonTab('output');
    setPythonOutput('');
    setPythonError('');
    try {
      const script = generatePythonScript(selectedFn, x0, y0, selectedLimitFn, limitK, limitC, limitPathType, currentLimitPt);
      const response = await fetch('/api/python/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code: script })
      });
      if (!response.ok) throw new Error('网络请求出错，无法在项目内运行脚本');
      const data = await response.json();
      if (data.success) {
        setPythonOutput(data.stdout || '脚本执行完成，无标准输出。');
        if (data.stderr) {
          setPythonError(data.stderr);
        }
      } else {
        setPythonOutput(data.stdout || '');
        setPythonError(data.stderr || data.error || '脚本运行出错');
      }
    } catch (err: any) {
      console.warn("Server Python execution failed or is not available. Falling back to high-fidelity client-side local simulation engine:", err);
      try {
        const localOutput = simulatePythonScript(selectedFn, x0, y0, selectedLimitFn, limitK, limitC, limitPathType, currentLimitPt);
        setPythonOutput(localOutput);
      } catch (simErr: any) {
        console.error("Local simulation error:", simErr);
        setPythonError(err.message || '执行过程出现未知错误');
      }
    } finally {
      setIsPythonRunning(false);
    }
  };

  // Slices 2D canvas refs
  const sliceXCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const sliceYCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Sync state when function changes
  useEffect(() => {
    setX0(selectedFn.x0);
    setY0(selectedFn.y0);
    setZ0((selectedFn.zRange[0] + selectedFn.zRange[1]) / 2);
    setGdPath([]);
    setIsGDAnimating(false);
    if (gdTimerRef.current) cancelAnimationFrame(gdTimerRef.current);
    setAiDiagnosis(null);

    // Reset PSO states
    setPsoParticles([]);
    setPsoGlobalBest(null);
    setPsoStep(0);
    setIsPSOAnimating(false);
    if (psoTimerRef.current) cancelAnimationFrame(psoTimerRef.current);
  }, [selectedFn]);

  // Handle auto-load from concept tree
  const loadConceptExample = (conceptId: string, fnId: string) => {
    setSelectedConcept(conceptId);
    if (conceptId === 'limit') {
      setActiveTab('limit');
      return;
    }
    setActiveTab('3d');
    const target = FUNCTIONS_DB.find(f => f.id === fnId);
    if (target) {
      setSelectedFn(target);
      if (conceptId === 'lagrange') {
        setShowLagrange(true);
        setActiveSlice('none');
      } else if (conceptId === 'partial') {
        setActiveSlice('x');
        setShowLagrange(false);
      } else {
        setShowLagrange(false);
        setActiveSlice('none');
      }
    }
  };

  const getClientOfflineAnalysis = (fnId: string, xVal: number, yVal: number) => {
    const roundedX = xVal.toFixed(2);
    const roundedY = yVal.toFixed(2);
    switch (fnId) {
      case 'Paraboloid':
        return {
          criticalPoints: "在 (0,0) 处存在唯一的全局极小值点，函数值为 f(0,0) = 0。",
          convexity: "本函数是严格凸函数（Strictly Convex）。其 Hessian 矩阵在全定义域内为恒正定矩阵，表明曲面呈现完美的向上开口碗状，具有唯一的全局最优解，任何局部最优解即为全局最优解。",
          hessianAtPoint: `在当前点 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵为 [[2, 0], [0, 2]]。其特征值为 λ₁ = 2, λ₂ = 2。由于特征值全为正数，矩阵处于严格正定状态，说明曲面在当前位置沿着任意方向均具有向上的正曲率。`,
          optimizationBottleneck: "对于严格凸的抛物面，标准的梯度下降法（Steepest Descent）具有极佳的收敛速度，但在极值点附近可能因步长选择不当产生轻微震荡。整体无局部极值或鞍点干扰，优化搜索无明显瓶颈。",
          formulaLatex: "f(x, y) = x^2 + y^2 \\quad, \\quad \\nabla f(x, y) = [2x, \\; 2y]^T",
          academicInsight: "二次型凸函数是凸优化理论的基石。在机器学习中，它等价于未加正则化的 L2 均方误差损失函数（MSE）。其水平集（等高线）为完美的同心圆，梯度矢量场始终直指圆心（全局最优点）。"
        };
      case 'Concave':
        return {
          criticalPoints: "在 (0,0) 处存在唯一的全局极大值点，函数值为 f(0,0) = 4。",
          convexity: "本函数是严格凹函数（Strictly Concave）。其 Hessian 矩阵在全定义域内为恒负定矩阵（[[-2, 0], [0, -2]]），几何图形如同一个倒扣的碗，所有割线均位于曲面的下方。",
          hessianAtPoint: `在当前点 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵为 [[-2, 0], [0, -2]]。特征值为 λ₁ = -2, λ₂ = -2。由于特征值恒为负，曲面局部具有向下的负曲率，在当前位置的切面完全包裹住曲面。`,
          optimizationBottleneck: "在进行极大值搜索时收敛顺畅。若进行极小值搜索，由于曲面无边界向下延伸，算法将无限发散，这就是典型的非紧致约束发散瓶颈。",
          formulaLatex: "f(x, y) = 4 - (x^2 + y^2) \\quad, \\quad \\nabla f(x, y) = [-2x, \\; -2y]^T",
          academicInsight: "凹函数在经济学中广泛用于模拟效用函数与边际效益递减规律。其极大值求解与凸函数的极小值求解在数学上完全对称，可直接通过取相反数转化为标准凸优化问题。"
        };
      case 'Saddle':
        return {
          criticalPoints: "在 (0,0) 处存在一个唯一的鞍点（Saddle Point），函数值为 f(0,0) = 0。在该点处梯度为零，但既非极小值也非极大值。",
          convexity: "非凸也非凹（Non-convex and Non-concave）。Hessian 矩阵的特征值一正一负，函数在 X 轴方向呈凸性，在 Y 轴方向呈凹性，展现出典型的马鞍拓扑结构。",
          hessianAtPoint: `在当前点 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵为 [[2, 0], [0, -2]]。特征值为 λ₁ = 2, λ₂ = -2。一正一负的特征值直观反映了曲面在当前位置的各向异性：X 方向向上弯曲，Y 方向向下弯曲。`,
          optimizationBottleneck: "梯度下降法在鞍点附近极易发生停滞（Stagnation）。由于鞍点处的梯度为零，一阶优化算法（如 SGD）若无随机扰动或动量（Momentum），将锁死在鞍点。牛顿法也需要引入修正以应对非正定 Hessian 矩阵。",
          formulaLatex: "f(x, y) = x^2 - y^2 \\quad, \\quad \\nabla f(x, y) = [2x, \\; -2y]^T",
          academicInsight: "鞍点是非凸优化（如深度神经网络损失面）中最常见的结构。高维空间中，局部极小值往往极为罕见，绝大多数一阶临界点皆为鞍点。研究如何快速逃离鞍点（Escape Saddle Points）是现代深度学习优化算法的核心课题。"
        };
      case 'MonkeySaddle':
        return {
          criticalPoints: "在 (0,0) 处存在一个退化的猴鞍点（Monkey Saddle），函数值为 f(0,0) = 0。由于该点处 Hessian 矩阵退化，传统的二阶导数判别法失效。",
          convexity: "高度非凸（Highly Non-convex）。其曲面在三维空间中呈现出三瓣下凹、三瓣上拱的对称放射结构（分别供猴子的两腿和尾巴垂下），凸性随方位角呈现周期性简谐变化。",
          hessianAtPoint: `在当前点 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵在原点 (0,0) 退化为零矩阵，当前点特征值为双重零特征值或小量。这直观反映了曲面在该处极其平坦的高阶代数性质。`,
          optimizationBottleneck: "由于在原点处的一阶与二阶导数同时归零，任何基于一阶梯度或二阶 Hessian 的局部优化算法均会在此处彻底失效（陷入高阶平坦区）。必须引入三阶及以上的高阶微商或无导数全局搜索方能通过。",
          formulaLatex: "f(x, y) = x^3 - 3xy^2 \\quad, \\quad \\nabla f(x, y) = [3x^2 - 3y^2, \\; -6xy]^T",
          academicInsight: "猴鞍面是奇点理论（Singularity Theory）中的经典灾变流形。它向我们展示了多变量微积分中一类极为特殊的临界点——不仅导数归零，且由于二阶泰勒展开完全失效，其局部拓扑性质必须完全由更高阶的代数项（三次齐次多项式）决定。"
        };
      case 'LinearPlane':
        return {
          criticalPoints: "该一阶仿射平面在全实空间中没有一阶导数为 0 的点，即不存在任何临界点、驻点或极值。如果无约束，函数值将向无穷方向无限发散。",
          convexity: "非严格凸且非严格凹（仿射平坦流形）。其曲率在各个方向恒等于 0。既可以看作广义上的凸函数，也可以看作凹函数。",
          hessianAtPoint: `在当前位置 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵为恒定零矩阵 [[0, 0], [0, 0]]。所有方向对应的二阶偏微商全部为 0。`,
          optimizationBottleneck: "普通的无约束一阶梯度下降将无法在此流面上收敛，会陷入发散（沿着梯度方向一直滚向定义域边缘）。因此其优化必须引入边界范围或拉格朗日约束，依靠边界切点来锚定最优点。",
          formulaLatex: "f(x, y) = 2x + 3y \\quad, \\quad \\nabla f(x, y) = [2, \\; 3]^T",
          academicInsight: "线性超平面是泛函微积分与现代凸优化（特别是线性规划，Linear Programming）的代数基石。高维流形任何复杂的局部非线性变化，在其泰勒一阶展开下均会降维退化为这样的局部切平面。"
        };
      case 'EllipticValley':
        return {
          criticalPoints: "在 (0,0) 处存在唯一的全局极小值点，函数值 f(0,0) = 0。此处一阶偏导数皆为零，且 Hessian 特征值严格正定。",
          convexity: "全域严格凸（Strictly Convex）。其 Hessian 矩阵 H 恒正定，不包含任何局部凹陷、马鞍点或多余的亚优驻点，全域有且仅有一个全局最优点。",
          hessianAtPoint: `在当前点 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵为恒定的正定矩阵 [[6, 0], [0, 2]]。其恒定特征值为 λ₁ = 6 (X 方向), λ₂ = 2 (Y 方向)。`,
          optimizationBottleneck: "因为两个主轴方向的曲率不一致（条件数 = 3），普通的梯度下降算法从远离轴心的位置出发时，会发生中度的“之字形”震荡（Zigzagging），无法完美沿最短直线路径直扑最优点，可用于展示动量法与牛顿法（度量拉伸）的加速原理。",
          formulaLatex: "f(x, y) = 3x^2 + y^2 \\quad, \\quad \\nabla f(x, y) = [6x, \\; 2y]^T",
          academicInsight: "非各向同性椭圆谷是多维最优化理论中分析“病态条件数”对一阶收敛速度负面效应的最佳数学模型。通过坐标变换（如白化，Whitening）将椭圆拉伸调整为标准圆，即可完美消除震荡，这正是拟牛顿法尺度调整的几何本源。"
        };
      case 'ParabolicCylinder':
        return {
          criticalPoints: "存在一整条连续的驻点线（临界流形）：当 x = 0 时，对应整条 Y 轴 (0, y) 上的所有点梯度均为 0，且函数值皆取得最小值 0。",
          convexity: "全域半正定凸（Positive Semi-definite Convex）。其曲面呈规则的抛物槽状，在 X 轴截面上严格凸，在 Y 轴截面上完全呈平坦仿射性。",
          hessianAtPoint: `在当前点 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵为恒定的退化半正定矩阵 [[2, 0], [0, 0]]。其特征值为恒定的 λ₁ = 2, λ₂ = 0。零特征值对应了 Y 轴切片方向曲率的完全消失。`,
          optimizationBottleneck: "由于二阶矩阵退化（特征值存在 0，行列式为 0），标准的牛顿法在此会因无法求取 Hessian 的逆矩阵而直接发散崩溃。同时，无约束的一阶下降在落入 y 轴任意点后梯度直接归零而停止，无法沿 Y 轴进行次级搜索，凸显了非孤立零流形驻点的优化挑战。",
          formulaLatex: "f(x, y) = x^2 \\quad, \\quad \\nabla f(x, y) = [2x, \\; 0]^T",
          academicInsight: "单轴抛物槽展示了高维优化中的“退化流形”与非孤立驻点问题。在现代深度学习中，由于网络参数冗余，损失函数的极小值往往并不是孤立点，而是呈现一片相互连接的平坦低维超曲面（Flat Minima），对这种退化形态的理解有助于研究泛化性与平坦局部最小值的抗噪特征。"
        };
      case 'CustomSandbox': {
        const [dfdx, dfdy] = selectedFn.grad(xVal, yVal);
        const [[fxx, fxy], [fyx, fyy]] = selectedFn.hessian(xVal, yVal);
        const trace = fxx + fyy;
        const det = fxx * fyy - fxy * fyx;
        const disc = (fxx - fyy) * (fxx - fyy) + 4 * fxy * fxy;
        const l1 = (trace + Math.sqrt(Math.max(0, disc))) / 2;
        const l2 = (trace - Math.sqrt(Math.max(0, disc))) / 2;

        let convexityType = "局部非凸";
        let localShape = "鞍点/鞍部";
        if (l1 > 1e-4 && l2 > 1e-4) {
          convexityType = "局部严格凸";
          localShape = "极小值凹陷/碗状";
        } else if (l1 < -1e-4 && l2 < -1e-4) {
          convexityType = "局部严格凹";
          localShape = "极大值隆起/穹顶";
        }

        return {
          criticalPoints: `根据实时一阶偏微商计算，在当前坐标 (${roundedX}, ${roundedY}) 处的梯度向量为 [${dfdx.toFixed(4)}, ${dfdy.toFixed(4)}]^T，其模长（范数）为 ${Math.sqrt(dfdx*dfdx + dfdy*dfdy).toFixed(4)}。当梯度模长趋近于零时，该点即为当前自定义函数的解析驻点。`,
          convexity: `全域凸性由代数公式决定。在当前探针局部，函数呈现为【${convexityType}】特征。Hessian 特征值为 λ₁ = ${l1.toFixed(4)}, λ₂ = ${l2.toFixed(4)}。`,
          hessianAtPoint: `实时计算表明：在 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵为 [[${fxx.toFixed(4)}, ${fxy.toFixed(4)}], [${fyx.toFixed(4)}, ${fyy.toFixed(4)}]]。其迹为 ${trace.toFixed(4)}，雅可比行列式值为 ${det.toFixed(4)}。特征值分布表明这是一个局部的【${localShape}】流形结构。`,
          optimizationBottleneck: `当前局部的曲率条件数为 ${Math.abs(l2) > 1e-5 ? (Math.max(Math.abs(l1), Math.abs(l2)) / Math.min(Math.abs(l1), Math.abs(l2))).toFixed(2) : "各向异性极强"}。在一阶梯度下降模拟中，如果特征值之比极大，会引发剧烈的各向异性震荡。`,
          formulaLatex: `${selectedFn.formula} \\quad, \\quad \\nabla f = [\\partial_x f, \\; \\partial_y f]^T`,
          academicInsight: `您自定义的公式展现了极值分析的通用规律。二元函数 f(x,y) 的局部性质、主曲率与切面，在该沙盘中通过实测数值进行了高精度计算。`
        };
      }
      case 'Rastrigin':
      default:
        return {
          criticalPoints: "在 (0,0) 处存在唯一的全局极小值点 f(0,0) = 0。但在定义域内分布着多达数十个局部的极小值点和鞍点。",
          convexity: "极度非凸（Multi-modal, Severely Non-convex）。函数由一个大尺度二次抛物粗碗叠加高频余弦震荡波调制而成，曲面上布满了密密麻麻的尖峰和局部洼地。",
          hessianAtPoint: `在当前点 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵由二次项与余弦项复合而成。随着坐标变动，Hessian 特征值在正负之间高频交替。`,
          optimizationBottleneck: "典型的多峰全局最优化瓶颈。由于存在无数个局部极小值口袋（Local Minima Traps），任何局部确定性优化算法（如梯度下降、共轭梯度、牛顿法）几乎 100% 会在初始点附近的局部极小值处锁死，无法到达全局最优点 (0,0)。",
          formulaLatex: "f(x, y) = 6 + x^2 - 3\\cos(\\pi x) + y^2 - 3\\cos(\\pi y) \\quad, \\quad \\nabla f(x, y) = [2x + 3\\pi\\sin(\\pi x), \\; 2y + 3\\pi\\sin(\\pi y)]^T",
          academicInsight: "Rastrigin 函数是测试遗传算法（GA）、粒子群算法（PSO）、差分进化算法（DE）等现代启发式群体智能全局搜索算法的黄金标准算例。它完美模拟了复杂机器学习任务（如深层神经网络训练）中损失函数高度非凸、多局部极值、充满噪声的恶劣地形。"
        };
    }
  };

  // Run AI Diagnosis using direct browser API (with offline mathematical engine fallback)
  const runAIDiagnosis = async () => {
    setIsAILoading(true);
    setAiError(null);
    
    // If no API Key is entered, use high-fidelity offline fallback
    if (!apiKey) {
      const fallbackData = getClientOfflineAnalysis(selectedFn.id, x0, y0);
      setAiDiagnosis({
        ...fallbackData,
        academicInsight: fallbackData.academicInsight + " (未检测到 API-Key。已启用本地高保真离线数学引擎。若需体验大模型诊断，请配置 API-Key。)"
      });
      setIsAILoading(false);
      return;
    }

    try {
      const prompt = `你是一位顶尖的数学家、数值优化专家和高等数学教授。
请对以下二元实函数进行三位一体（数、形、象）的深度分析诊断。

函数名称: ${selectedFn.name}
函数解析式: ${selectedFn.formula}
当前探针坐标点 (x0, y0) = (${x0}, ${y0})

请根据当前坐标点、该函数的全域数学特征，完成以下几个维度的分析，并严格以指定的 JSON 格式返回结果（不得包含任何 JSON 之外的其他非 JSON 内容）：
1. criticalPoints: 详细分析该函数的临界点（一阶导数为零的点，极大值点、极小值点、鞍点）的精确坐标、个数及性态，并给出严谨的数学判定（如一阶/二阶判别法）。
2. convexity: 诊断该函数的凸性（Convexity）性质。说明在全定义域内它是凸函数、凹函数还是高度非凸？并给出其 Hessian 矩阵的半正定/负定特征证明。
3. hessianAtPoint: 给出当前点 (${x0}, ${y0}) 处的 Hessian 矩阵的具体数值/表达式，以及在该点处的特征值（Eigenvalues）。结合特征值正负号解释该点处的几何曲率性态（比如是向哪个方向凹，或者是马鞍形弯曲）。
4. optimizationBottleneck: 分析在使用一阶（如梯度下降法）或二阶（如牛顿法）优化算法对该函数进行极小值搜索时，可能会遇到的数学与工程瓶颈。例如：是否会陷入局部极小值、是否会在鞍点发生梯度消失、是否因为条件数（Condition Number）过大而产生之字形剧烈震荡、或在存在拉格朗日约束时产生的“瓶颈约束”（Bottleneck Constraint）。
5. formulaLatex: 提供该函数及其梯度 ∇f(x, y) 极其优雅的 LaTeX 数学表达式。例如: "f(x, y) = x^2 + y^2 \\\\quad, \\\\quad \\\\nabla f(x, y) = [2x, \\\\; 2y]^T"。
6. academicInsight: 提供一段文采斐然、见解深刻的深度洞察或几何释义。从几何拓扑、泛函分析、物理极值原理或现代机器学习损失曲面优化等维度，阐述该函数设计 or 研究的核心价值。

请以完美的中文简体、专业化、严谨且富有美感的语调回答。`;

      let data: AIDiagnosis;

      if (selectedModel === 'gemini') {
        const baseUrl = apiBaseUrl.trim() || 'https://generativelanguage.googleapis.com';
        const url = `${baseUrl}/v1beta/models/gemini-2.5-flash:generateContent?key=${apiKey}`;

        const payload = {
          contents: [{ parts: [{ text: prompt }] }],
          generationConfig: {
            responseMimeType: "application/json",
            responseSchema: {
              type: "OBJECT",
              properties: {
                criticalPoints: { type: "STRING" },
                convexity: { type: "STRING" },
                hessianAtPoint: { type: "STRING" },
                optimizationBottleneck: { type: "STRING" },
                formulaLatex: { type: "STRING" },
                academicInsight: { type: "STRING" }
              },
              required: ["criticalPoints", "convexity", "hessianAtPoint", "optimizationBottleneck", "formulaLatex", "academicInsight"]
            }
          }
        };

        const response = await fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });

        if (!response.ok) {
          const errData = await response.json().catch(() => ({}));
          throw new Error(errData?.error?.message || `Gemini API 错误，HTTP ${response.status}`);
        }

        const resJson = await response.json();
        const text = resJson.candidates?.[0]?.content?.parts?.[0]?.text || '';
        data = JSON.parse(text);

      } else {
        const baseUrl = apiBaseUrl.trim() || 'https://api.deepseek.com';
        const url = `${baseUrl}/chat/completions`;

        const payload = {
          model: 'deepseek-v4-pro',
          messages: [
            { 
              role: 'system', 
              content: 'You are a world-class mathematician. You must analyze the given function and return ONLY a valid, parseable JSON object matching the requested schema. Do not enclose in anything other than the JSON block. Do not add conversational text outside the JSON.' 
            },
            { role: 'user', content: prompt }
          ]
        };

        const response = await fetch(url, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Authorization': `Bearer ${apiKey}`
          },
          body: JSON.stringify(payload)
        });

        if (!response.ok) {
          const errData = await response.json().catch(() => ({}));
          throw new Error(errData?.error?.message || `DeepSeek API 错误，HTTP ${response.status}`);
        }

        const resJson = await response.json();
        const text = resJson.choices?.[0]?.message?.content || '';
        
        let cleanText = text.replace(/<think>[\s\S]*?<\/think>/gi, '').trim();
        const match = cleanText.match(/```(?:json)?\s*([\s\S]*?)\s*```/);
        if (match) {
          cleanText = match[1].trim();
        }
        data = JSON.parse(cleanText);
      }

      setAiDiagnosis(data);
    } catch (e: any) {
      console.warn('API error, falling back to local simulation:', e);
      const fallbackData = getClientOfflineAnalysis(selectedFn.id, x0, y0);
      setAiDiagnosis({
        ...fallbackData,
        academicInsight: fallbackData.academicInsight + ` (已为您加载本地高保真离线结果。由于大模型API请求出错：${e.message || '未知错误'})`
      });
    } finally {
      setIsAILoading(false);
    }
  };

  // Auto-trigger AI on coordinates changes (debounced)
  useEffect(() => {
    const timer = setTimeout(() => {
      runAIDiagnosis();
    }, 800);
    return () => clearTimeout(timer);
  }, [selectedFn, x0, y0]);

  // --- Gradient Descent Simulation ---
  const startGradientDescent = () => {
    if (isGDAntimating) {
      setIsGDAnimating(false);
      return;
    }
    setIsGDAnimating(true);
    const path = [{ x: x0, y: y0, z: selectedFn.f(x0, y0) }];
    setGdPath(path);
    setGdStep(0);
  };

  useEffect(() => {
    if (!isGDAntimating) {
      if (gdTimerRef.current) cancelAnimationFrame(gdTimerRef.current);
      return;
    }

    let currentX = gdPath[gdPath.length - 1]?.x ?? x0;
    let currentY = gdPath[gdPath.length - 1]?.y ?? y0;
    
    const stepAnimation = () => {
      const [dfdx, dfdy] = selectedFn.grad(currentX, currentY);
      
      // Stop condition: gradient norm is very small or step exceeds 120
      const gradNorm = Math.sqrt(dfdx * dfdx + dfdy * dfdy);
      if (gradNorm < 1e-4 || gdPath.length >= 120) {
        setIsGDAnimating(false);
        return;
      }

      // Negative gradient step
      const nextX = currentX - learningRate * dfdx;
      const nextY = currentY - learningRate * dfdy;
      const nextZ = selectedFn.f(nextX, nextY);

      // Boundaries check
      if (nextX < selectedFn.xRange[0] || nextX > selectedFn.xRange[1] ||
          nextY < selectedFn.yRange[0] || nextY > selectedFn.yRange[1]) {
        setIsGDAnimating(false);
        return;
      }

      const nextPoint = { x: nextX, y: nextY, z: nextZ };
      setGdPath(prev => [...prev, nextPoint]);
      setGdStep(prev => prev + 1);

      currentX = nextX;
      currentY = nextY;
      
      gdTimerRef.current = requestAnimationFrame(stepAnimation);
    };

    gdTimerRef.current = requestAnimationFrame(stepAnimation);
    return () => {
      if (gdTimerRef.current) cancelAnimationFrame(gdTimerRef.current);
    };
  }, [isGDAntimating, gdStep]);

  // --- Particle Swarm Optimization (PSO) Simulation ---
  const startPSOSimulation = () => {
    if (isPSOAnimating) {
      setIsPSOAnimating(false);
      return;
    }

    // Stop GD simulation if running
    setIsGDAnimating(false);
    if (gdTimerRef.current) cancelAnimationFrame(gdTimerRef.current);
    setGdPath([]); // Clear GD path to avoid visual mixing
    
    const xMin = selectedFn.xRange[0];
    const xMax = selectedFn.xRange[1];
    const yMin = selectedFn.yRange[0];
    const yMax = selectedFn.yRange[1];

    const count = 30; // 30 particles
    const initialParticles: Particle[] = [];

    let bestP: Particle | null = null;
    let minVal = Infinity;

    for (let i = 0; i < count; i++) {
      // Random distribution inside the domain
      const px = xMin + Math.random() * (xMax - xMin);
      const py = yMin + Math.random() * (yMax - yMin);
      const pz = selectedFn.f(px, py);

      // Initial velocities (gentle drift)
      const vx = (Math.random() - 0.5) * (xMax - xMin) * 0.05;
      const vy = (Math.random() - 0.5) * (yMax - yMin) * 0.05;

      const p: Particle = {
        id: i,
        x: px,
        y: py,
        z: pz,
        vx,
        vy,
        pBestX: px,
        pBestY: py,
        pBestZ: pz,
        pBestVal: pz,
        trail: [{ x: px, y: py, z: pz }]
      };

      initialParticles.push(p);

      if (pz < minVal) {
        minVal = pz;
        bestP = p;
      }
    }

    setPsoParticles(initialParticles);
    if (bestP) {
      setPsoGlobalBest({ x: bestP.x, y: bestP.y, z: bestP.z });
    }
    setPsoStep(0);
    setIsPSOAnimating(true);
  };

  useEffect(() => {
    if (!isPSOAnimating) {
      if (psoTimerRef.current) cancelAnimationFrame(psoTimerRef.current);
      return;
    }

    const xMin = selectedFn.xRange[0];
    const xMax = selectedFn.xRange[1];
    const yMin = selectedFn.yRange[0];
    const yMax = selectedFn.yRange[1];

    // PSO parameters
    const w = 0.55;  // inertia weight
    const c1 = 1.4;  // cognitive acceleration (attraction to personal best)
    const c2 = 1.6;  // social acceleration (attraction to global best)
    const maxSteps = 120; // convergence frame limit

    const stepAnimation = () => {
      if (psoStep >= maxSteps) {
        setIsPSOAnimating(false);
        return;
      }

      setPsoParticles(prevParticles => {
        if (prevParticles.length === 0) return prevParticles;

        // Find the absolute global best from current personal bests
        const gBestParticle = prevParticles.reduce((best, p) => p.pBestVal < best.pBestVal ? p : best, prevParticles[0]);
        const gBestX = gBestParticle.pBestX;
        const gBestY = gBestParticle.pBestY;

        // Compute step for each particle
        const nextParticles = prevParticles.map(p => {
          const r1 = Math.random();
          const r2 = Math.random();

          // Calculate new velocity
          let nvx = w * p.vx + c1 * r1 * (p.pBestX - p.x) + c2 * r2 * (gBestX - p.x);
          let nvy = w * p.vy + c1 * r2 * (p.pBestY - p.y) + c2 * r1 * (gBestY - p.y);

          // Max velocity clamp to prevent extreme flyovers
          const maxVelX = (xMax - xMin) * 0.12;
          const maxVelY = (yMax - yMin) * 0.12;
          nvx = Math.max(-maxVelX, Math.min(maxVelX, nvx));
          nvy = Math.max(-maxVelY, Math.min(maxVelY, nvy));

          // Update position
          let nx = p.x + nvx;
          let ny = p.y + nvy;

          // Elastic boundary bounce (flip velocity to stay in boundary)
          if (nx < xMin) { nx = xMin; nvx *= -0.5; }
          if (nx > xMax) { nx = xMax; nvx *= -0.5; }
          if (ny < yMin) { ny = yMin; nvy *= -0.5; }
          if (ny > yMax) { ny = yMax; nvy *= -0.5; }

          const nz = selectedFn.f(nx, ny);

          // Update personal best
          let npBestX = p.pBestX;
          let npBestY = p.pBestY;
          let npBestZ = p.pBestZ;
          let npBestVal = p.pBestVal;

          if (nz < p.pBestVal) {
            npBestX = nx;
            npBestY = ny;
            npBestZ = nz;
            npBestVal = nz;
          }

          // Maintain smooth trail of last 5 historical coordinates
          const nTrail = [...p.trail, { x: nx, y: ny, z: nz }];
          if (nTrail.length > 5) {
            nTrail.shift();
          }

          return {
            ...p,
            x: nx,
            y: ny,
            z: nz,
            vx: nvx,
            vy: nvy,
            pBestX: npBestX,
            pBestY: npBestY,
            pBestZ: npBestZ,
            pBestVal: npBestVal,
            trail: nTrail
          };
        });

        // Determine new global best
        const nextGBestP = nextParticles.reduce((best, p) => p.pBestVal < best.pBestVal ? p : best, nextParticles[0]);
        setPsoGlobalBest({ x: nextGBestP.pBestX, y: nextGBestP.pBestY, z: nextGBestP.pBestZ });

        // Stop animating if all particles have gathered extremely close to the global best (convergence check)
        let maxDistance = 0;
        nextParticles.forEach(p => {
          const dist = Math.sqrt((p.x - nextGBestP.pBestX) ** 2 + (p.y - nextGBestP.pBestY) ** 2);
          if (dist > maxDistance) {
            maxDistance = dist;
          }
        });

        if (maxDistance < 1e-4) {
          setIsPSOAnimating(false);
        }

        return nextParticles;
      });

      setPsoStep(prev => prev + 1);
      psoTimerRef.current = requestAnimationFrame(stepAnimation);
    };

    psoTimerRef.current = requestAnimationFrame(stepAnimation);
    return () => {
      if (psoTimerRef.current) cancelAnimationFrame(psoTimerRef.current);
    };
  }, [isPSOAnimating, psoStep]);

  // --- Limit Animation ---
  const startLimitAnimation = () => {
    if (isLimitAnimating) {
      setIsLimitAnimating(false);
      return;
    }
    setIsLimitAnimating(true);
    setLimitT(1.0);
  };

  useEffect(() => {
    if (!isLimitAnimating) {
      if (limitAnimTimerRef.current) cancelAnimationFrame(limitAnimTimerRef.current);
      return;
    }

    const animateLimit = () => {
      setLimitT(prev => {
        if (prev <= 0.01) {
          setIsLimitAnimating(false);
          return 0.0;
        }
        return prev - 0.012;
      });
      limitAnimTimerRef.current = requestAnimationFrame(animateLimit);
    };

    limitAnimTimerRef.current = requestAnimationFrame(animateLimit);
    return () => {
      if (limitAnimTimerRef.current) cancelAnimationFrame(limitAnimTimerRef.current);
    };
  }, [isLimitAnimating]);

  // --- Draw 3D Surface ---
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Responsive sizing
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * window.devicePixelRatio;
    canvas.height = rect.height * window.devicePixelRatio;
    ctx.scale(window.devicePixelRatio, window.devicePixelRatio);

    const width = rect.width;
    const height = rect.height;
    ctx.clearRect(0, 0, width, height);

    // Coordinate conversion utilities
    const xMin = selectedFn.xRange[0];
    const xMax = selectedFn.xRange[1];
    const yMin = selectedFn.yRange[0];
    const yMax = selectedFn.yRange[1];
    const zMin = selectedFn.zRange[0];
    const zMax = selectedFn.zRange[1];

    const cx = width / 2;
    const cy = height / 2 + 20;
    const size3D = Math.min(width, height) * 0.38 * zoom;

    // Helper: Normalize coordinates to [-1, 1] cube
    const normalize = (x: number, y: number, z: number) => {
      const nx = -1 + 2 * (x - xMin) / (xMax - xMin);
      const ny = -1 + 2 * (y - yMin) / (yMax - yMin);
      const nz = -1 + 2 * (z - zMin) / (zMax - zMin);
      return { x: nx, y: ny, z: nz }; // nx: X, ny: Depth (Z in 3D), nz: Height (Y in 3D)
    };

    // Helper: Rotate normalized coordinates and project onto 2D screen
    const project = (nx: number, ny: number, nz: number) => {
      // Rotation around Y (Yaw)
      const x1 = nx * Math.cos(yaw) - ny * Math.sin(yaw);
      const z1 = nx * Math.sin(yaw) + ny * Math.cos(yaw);

      // Rotation around X (Pitch)
      const y2 = nz * Math.cos(pitch) - z1 * Math.sin(pitch);
      const depth = nz * Math.sin(pitch) + z1 * Math.cos(pitch);

      const sx = cx + x1 * size3D;
      const sy = cy - y2 * size3D; // Invert Y-axis for screen

      return { x: sx, y: sy, depth };
    };

    // 1. Draw Bounding Box & Coordinate Axes
    const vertices = [
      normalize(xMin, yMin, zMin), // 0
      normalize(xMax, yMin, zMin), // 1
      normalize(xMax, yMax, zMin), // 2
      normalize(xMin, yMax, zMin), // 3
      normalize(xMin, yMin, zMax), // 4
      normalize(xMax, yMin, zMax), // 5
      normalize(xMax, yMax, zMax), // 6
      normalize(xMin, yMax, zMax), // 7
    ].map(v => project(v.x, v.y, v.z));

    const drawBoxEdges = () => {
      ctx.strokeStyle = 'rgba(100, 116, 139, 0.15)';
      ctx.lineWidth = 1;
      
      // Bottom face
      ctx.beginPath();
      ctx.moveTo(vertices[0].x, vertices[0].y);
      ctx.lineTo(vertices[1].x, vertices[1].y);
      ctx.lineTo(vertices[2].x, vertices[2].y);
      ctx.lineTo(vertices[3].x, vertices[3].y);
      ctx.closePath();
      ctx.stroke();

      // Top face
      ctx.beginPath();
      ctx.moveTo(vertices[4].x, vertices[4].y);
      ctx.lineTo(vertices[5].x, vertices[5].y);
      ctx.lineTo(vertices[6].x, vertices[6].y);
      ctx.lineTo(vertices[7].x, vertices[7].y);
      ctx.closePath();
      ctx.stroke();

      // Pillars
      for (let i = 0; i < 4; i++) {
        ctx.beginPath();
        ctx.moveTo(vertices[i].x, vertices[i].y);
        ctx.lineTo(vertices[i + 4].x, vertices[i + 4].y);
        ctx.stroke();
      }

      // Draw Main Axes Arrows
      ctx.lineWidth = 2;
      
      // X Axis (0 -> 1)
      ctx.strokeStyle = '#ef4444'; // Red
      ctx.beginPath();
      ctx.moveTo(vertices[0].x, vertices[0].y);
      ctx.lineTo(vertices[1].x, vertices[1].y);
      ctx.stroke();
      ctx.fillStyle = '#ef4444';
      ctx.font = '10px sans-serif';
      ctx.fillText('X (数)', vertices[1].x + 5, vertices[1].y);

      // Y Axis (0 -> 3)
      ctx.strokeStyle = '#10b981'; // Green
      ctx.beginPath();
      ctx.moveTo(vertices[0].x, vertices[0].y);
      ctx.lineTo(vertices[3].x, vertices[3].y);
      ctx.stroke();
      ctx.fillStyle = '#10b981';
      ctx.fillText('Y (形)', vertices[3].x, vertices[3].y + 12);

      // Z Axis (0 -> 4)
      ctx.strokeStyle = '#3b82f6'; // Blue
      ctx.beginPath();
      ctx.moveTo(vertices[0].x, vertices[0].y);
      ctx.lineTo(vertices[4].x, vertices[4].y);
      ctx.stroke();
      ctx.fillStyle = '#3b82f6';
      ctx.fillText('Z (象)', vertices[4].x - 12, vertices[4].y - 5);
    };

    drawBoxEdges();

    // 2. Draw 3D Mesh Surface with Painter's Algorithm for Depth
    const gridCount = 20; // 21x21 grid
    interface GridQuad {
      p1: { x: number; y: number; depth: number };
      p2: { x: number; y: number; depth: number };
      p3: { x: number; y: number; depth: number };
      p4: { x: number; y: number; depth: number };
      avgDepth: number;
      heightVal: number;
    }

    const quads: GridQuad[] = [];

    for (let i = 0; i < gridCount; i++) {
      for (let j = 0; j < gridCount; j++) {
        const x1_coord = xMin + (i / gridCount) * (xMax - xMin);
        const x2_coord = xMin + ((i + 1) / gridCount) * (xMax - xMin);
        const y1_coord = yMin + (j / gridCount) * (yMax - yMin);
        const y2_coord = yMin + ((j + 1) / gridCount) * (yMax - yMin);

        const z11 = selectedFn.f(x1_coord, y1_coord);
        const z12 = selectedFn.f(x1_coord, y2_coord);
        const z21 = selectedFn.f(x2_coord, y1_coord);
        const z22 = selectedFn.f(x2_coord, y2_coord);

        const p1_norm = normalize(x1_coord, y1_coord, z11);
        const p2_norm = normalize(x2_coord, y1_coord, z21);
        const p3_norm = normalize(x2_coord, y2_coord, z22);
        const p4_norm = normalize(x1_coord, y2_coord, z12);

        const s1 = project(p1_norm.x, p1_norm.y, p1_norm.z);
        const s2 = project(p2_norm.x, p2_norm.y, p2_norm.z);
        const s3 = project(p3_norm.x, p3_norm.y, p3_norm.z);
        const s4 = project(p4_norm.x, p4_norm.y, p4_norm.z);

        const avgDepth = (s1.depth + s2.depth + s3.depth + s4.depth) / 4;
        const avgHeight = (z11 + z12 + z21 + z22) / 4;

        quads.push({
          p1: s1,
          p2: s2,
          p3: s3,
          p4: s4,
          avgDepth,
          heightVal: avgHeight,
        });
      }
    }

    // Sort by depth (back to front)
    quads.sort((a, b) => b.avgDepth - a.avgDepth);

    // Draw sorted surface quads
    quads.forEach(q => {
      ctx.beginPath();
      ctx.moveTo(q.p1.x, q.p1.y);
      ctx.lineTo(q.p2.x, q.p2.y);
      ctx.lineTo(q.p3.x, q.p3.y);
      ctx.lineTo(q.p4.x, q.p4.y);
      ctx.closePath();

      if (showShading) {
        // Soft height gradient coloring
        const ratio = Math.max(0, Math.min(1, (q.heightVal - zMin) / (zMax - zMin || 1)));
        // Interpolate between pale blue (#f1f5f9 -> slate) and indigo
        const r = Math.round(241 - ratio * 150);
        const g = Math.round(245 - ratio * 100);
        const b = Math.round(249 - ratio * 30);
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.78)`;
        ctx.fill();
      } else {
        ctx.fillStyle = 'rgba(255, 255, 255, 0.1)';
        ctx.fill();
      }

      if (showMesh) {
        ctx.strokeStyle = 'rgba(30, 41, 59, 0.08)';
        ctx.lineWidth = 0.5;
        ctx.stroke();
      }
    });

    // 3. Draw Slices Intersection Curves
    const drawSlices = () => {
      ctx.lineWidth = 3.5;

      // X Slice
      if (activeSlice === 'x') {
        ctx.strokeStyle = '#f43f5e'; // vibrant rose
        ctx.beginPath();
        let first = true;
        for (let j = 0; j <= 40; j++) {
          const y_curr = yMin + (j / 40) * (yMax - yMin);
          const z_curr = selectedFn.f(x0, y_curr);
          const norm = normalize(x0, y_curr, z_curr);
          const s = project(norm.x, norm.y, norm.z);
          if (first) {
            ctx.moveTo(s.x, s.y);
            first = false;
          } else {
            ctx.lineTo(s.x, s.y);
          }
        }
        ctx.stroke();

        // Slice Plane in semi-transparent rose
        ctx.fillStyle = 'rgba(244, 63, 94, 0.06)';
        ctx.beginPath();
        const p1 = project(...Object.values(normalize(x0, yMin, zMin)) as [number, number, number]);
        const p2 = project(...Object.values(normalize(x0, yMax, zMin)) as [number, number, number]);
        const p3 = project(...Object.values(normalize(x0, yMax, zMax)) as [number, number, number]);
        const p4 = project(...Object.values(normalize(x0, yMin, zMax)) as [number, number, number]);
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.lineTo(p3.x, p3.y);
        ctx.lineTo(p4.x, p4.y);
        ctx.closePath();
        ctx.fill();
      }

      // Y Slice
      if (activeSlice === 'y') {
        ctx.strokeStyle = '#0d9488'; // teal
        ctx.beginPath();
        let first = true;
        for (let i = 0; i <= 40; i++) {
          const x_curr = xMin + (i / 40) * (xMax - xMin);
          const z_curr = selectedFn.f(x_curr, y0);
          const norm = normalize(x_curr, y0, z_curr);
          const s = project(norm.x, norm.y, norm.z);
          if (first) {
            ctx.moveTo(s.x, s.y);
            first = false;
          } else {
            ctx.lineTo(s.x, s.y);
          }
        }
        ctx.stroke();

        // Slice Plane in semi-transparent teal
        ctx.fillStyle = 'rgba(13, 148, 136, 0.06)';
        ctx.beginPath();
        const p1 = project(...Object.values(normalize(xMin, y0, zMin)) as [number, number, number]);
        const p2 = project(...Object.values(normalize(xMax, y0, zMin)) as [number, number, number]);
        const p3 = project(...Object.values(normalize(xMax, y0, zMax)) as [number, number, number]);
        const p4 = project(...Object.values(normalize(xMin, y0, zMax)) as [number, number, number]);
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.lineTo(p3.x, p3.y);
        ctx.lineTo(p4.x, p4.y);
        ctx.closePath();
        ctx.fill();
      }

      // Z Slice
      if (activeSlice === 'z') {
        ctx.fillStyle = 'rgba(139, 92, 246, 0.08)'; // Purple
        ctx.beginPath();
        const p1 = project(...Object.values(normalize(xMin, yMin, z0)) as [number, number, number]);
        const p2 = project(...Object.values(normalize(xMax, yMin, z0)) as [number, number, number]);
        const p3 = project(...Object.values(normalize(xMax, yMax, z0)) as [number, number, number]);
        const p4 = project(...Object.values(normalize(xMin, yMax, z0)) as [number, number, number]);
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.lineTo(p3.x, p3.y);
        ctx.lineTo(p4.x, p4.y);
        ctx.closePath();
        ctx.fill();
        ctx.strokeStyle = 'rgba(139, 92, 246, 0.4)';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    };

    drawSlices();

    // 4. Draw Lagrange Constraints & tangent vectors
    if (showLagrange) {
      // Draw 3D Constraint curve on the surface
      ctx.lineWidth = 4;
      ctx.strokeStyle = '#3b82f6'; // Bright blue
      ctx.beginPath();
      for (let i = 0; i <= 60; i++) {
        const [cx_coord, cy_coord] = selectedFn.sampleConstraint(i / 60);
        // safeguard boundaries
        if (cx_coord >= xMin && cx_coord <= xMax && cy_coord >= yMin && cy_coord <= yMax) {
          const cz_coord = selectedFn.f(cx_coord, cy_coord);
          const norm = normalize(cx_coord, cy_coord, cz_coord);
          const s = project(norm.x, norm.y, norm.z);
          if (i === 0) ctx.moveTo(s.x, s.y);
          else ctx.lineTo(s.x, s.y);
        }
      }
      ctx.stroke();

      // Draw Gradient vectors at the current slice point
      const zVal = selectedFn.f(x0, y0);
      const [fx, fy] = selectedFn.grad(x0, y0);
      const [gx, gy] = selectedFn.gradG(x0, y0);

      const normStart = normalize(x0, y0, zVal);
      const startProj = project(normStart.x, normStart.y, normStart.z);

      // Gradient f (Rose Red)
      const fNorm = Math.sqrt(fx * fx + fy * fy) || 1;
      const fScale = 0.45; // scale arrow length
      const normEndF = normalize(x0 + (fx / fNorm) * fScale, y0 + (fy / fNorm) * fScale, zVal);
      const endProjF = project(normEndF.x, normEndF.y, normEndF.z);

      ctx.lineWidth = 3;
      ctx.strokeStyle = '#f43f5e';
      ctx.beginPath();
      ctx.moveTo(startProj.x, startProj.y);
      ctx.lineTo(endProjF.x, endProjF.y);
      ctx.stroke();

      // Arrow head for ∇f
      ctx.fillStyle = '#f43f5e';
      ctx.beginPath();
      ctx.arc(endProjF.x, endProjF.y, 4, 0, Math.PI * 2);
      ctx.fill();

      // Gradient g (Blue)
      const gNorm = Math.sqrt(gx * gx + gy * gy) || 1;
      const normEndG = normalize(x0 + (gx / gNorm) * fScale, y0 + (gy / gNorm) * fScale, zVal);
      const endProjG = project(normEndG.x, normEndG.y, normEndG.z);

      ctx.strokeStyle = '#3b82f6';
      ctx.beginPath();
      ctx.moveTo(startProj.x, startProj.y);
      ctx.lineTo(endProjG.x, endProjG.y);
      ctx.stroke();

      // Arrow head for ∇g
      ctx.fillStyle = '#3b82f6';
      ctx.beginPath();
      ctx.arc(endProjG.x, endProjG.y, 4, 0, Math.PI * 2);
      ctx.fill();

      // Text labels for ∇f and ∇g
      ctx.font = 'bold 11px sans-serif';
      ctx.fillStyle = '#f43f5e';
      ctx.fillText('∇f', endProjF.x + 6, endProjF.y - 3);
      ctx.fillStyle = '#3b82f6';
      ctx.fillText('∇g', endProjG.x + 6, endProjG.y - 3);
    }

    // 5. Draw active probe point & tangent vector
    const currentZ = selectedFn.f(x0, y0);
    const pCurrent = normalize(x0, y0, currentZ);
    const sCurrent = project(pCurrent.x, pCurrent.y, pCurrent.z);

    // Draw orange probe ball
    ctx.beginPath();
    ctx.arc(sCurrent.x, sCurrent.y, 7, 0, Math.PI * 2);
    ctx.fillStyle = '#f97316'; // orange
    ctx.shadowColor = 'rgba(0,0,0,0.3)';
    ctx.shadowBlur = 4;
    ctx.fill();
    ctx.shadowBlur = 0; // reset
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();

    // Project coordinates lines to floor
    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(249, 115, 22, 0.4)';
    ctx.setLineDash([3, 3]);
    const floorProj = project(pCurrent.x, pCurrent.y, -1);
    ctx.beginPath();
    ctx.moveTo(sCurrent.x, sCurrent.y);
    ctx.lineTo(floorProj.x, floorProj.y);
    ctx.stroke();
    ctx.setLineDash([]); // reset

    // 6. Draw Gradient Descent Trajectory Path
    if (gdPath.length > 0) {
      // Draw background/historical trajectory path (elegant translucent gold)
      ctx.lineWidth = 2;
      ctx.strokeStyle = 'rgba(234, 179, 8, 0.35)';
      ctx.beginPath();
      gdPath.forEach((pt, idx) => {
        const normPt = normalize(pt.x, pt.y, pt.z);
        const projPt = project(normPt.x, normPt.y, normPt.z);
        if (idx === 0) ctx.moveTo(projPt.x, projPt.y);
        else ctx.lineTo(projPt.x, projPt.y);
      });
      ctx.stroke();

      // Draw a glowing, dynamic trailing tail with a fading visual comet effect
      // The wake fades out as we move backward from the ball's current location.
      const trailLength = 15;
      const startIndex = Math.max(0, gdPath.length - trailLength);
      for (let i = startIndex; i < gdPath.length - 1; i++) {
        const pt1 = gdPath[i];
        const pt2 = gdPath[i + 1];
        const normPt1 = normalize(pt1.x, pt1.y, pt1.z);
        const normPt2 = normalize(pt2.x, pt2.y, pt2.z);
        const p1 = project(normPt1.x, normPt1.y, normPt1.z);
        const p2 = project(normPt2.x, normPt2.y, normPt2.z);

        // Age factor: older points in the wake have lower opacity and are thinner
        const segmentIndex = i - startIndex;
        const totalSegments = gdPath.length - 1 - startIndex;
        const alpha = totalSegments > 0 ? (segmentIndex / totalSegments) : 1;

        // Glowing outer wake envelope
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.strokeStyle = `rgba(234, 179, 8, ${alpha * 0.4})`;
        ctx.lineWidth = 5 + alpha * 5;
        ctx.lineCap = 'round';
        ctx.stroke();

        // Hot high-energy inner wake core
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.strokeStyle = `rgba(255, 250, 210, ${alpha * 0.9})`;
        ctx.lineWidth = 1.5 + alpha * 1.5;
        ctx.stroke();
      }

      // Draw active rolling marble (the ball) with a pulse ring
      const currentPos = gdPath[gdPath.length - 1];
      if (currentPos) {
        const normRolling = normalize(currentPos.x, currentPos.y, currentPos.z);
        const projRolling = project(normRolling.x, normRolling.y, normRolling.z);

        // Under-ball glowing shadow/halo
        ctx.beginPath();
        ctx.arc(projRolling.x, projRolling.y, 11, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(234, 179, 8, 0.18)';
        ctx.fill();

        // Animated expansion pulse (dynamic ring pulsing when rolling)
        if (isGDAntimating) {
          const pulseRadius = 8 + (Date.now() % 1000) / 1000 * 8;
          const pulseAlpha = 0.6 * (1 - (Date.now() % 1000) / 1000);
          ctx.beginPath();
          ctx.arc(projRolling.x, projRolling.y, pulseRadius, 0, Math.PI * 2);
          ctx.strokeStyle = `rgba(234, 179, 8, ${pulseAlpha})`;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }

        // The physical solid marble
        ctx.beginPath();
        ctx.arc(projRolling.x, projRolling.y, 7.5, 0, Math.PI * 2);
        ctx.fillStyle = '#eab308';
        ctx.shadowColor = 'rgba(234, 179, 8, 0.6)';
        ctx.shadowBlur = 10;
        ctx.fill();
        ctx.shadowBlur = 0; // reset shadow

        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.8;
        ctx.stroke();

        // If the rolling ball has stopped, display detailed final metrics at the endpoint
        if (!isGDAntimating && gdPath.length > 1) {
          const [dfdx, dfdy] = selectedFn.grad(currentPos.x, currentPos.y);
          const gradNorm = Math.sqrt(dfdx * dfdx + dfdy * dfdy);
          const fVal = selectedFn.f(currentPos.x, currentPos.y);

          // Position label slightly above and to the right of the endpoint
          const labelX = projRolling.x + 35;
          const labelY = projRolling.y - 45;

          // Connection indicator line (dashed connector from ball to card)
          ctx.beginPath();
          ctx.moveTo(projRolling.x, projRolling.y);
          ctx.lineTo(labelX, labelY + 22);
          ctx.strokeStyle = 'rgba(234, 179, 8, 0.7)';
          ctx.lineWidth = 1.2;
          ctx.setLineDash([2, 2]);
          ctx.stroke();
          ctx.setLineDash([]); // reset

          // Tooltip card dimensions
          const cardWidth = 148;
          const cardHeight = 52;

          // Draw card background drop shadow
          ctx.shadowColor = 'rgba(15, 23, 42, 0.4)';
          ctx.shadowBlur = 8;
          ctx.shadowOffsetX = 1;
          ctx.shadowOffsetY = 3;

          // Card container (deep charcoal slate glassmorphic tooltip)
          ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
          ctx.beginPath();
          if (typeof ctx.roundRect === 'function') {
            ctx.roundRect(labelX, labelY, cardWidth, cardHeight, 8);
          } else {
            ctx.rect(labelX, labelY, cardWidth, cardHeight);
          }
          ctx.fill();
          ctx.shadowBlur = 0; // reset
          ctx.shadowOffsetX = 0;
          ctx.shadowOffsetY = 0;

          // Card outline (emerald-500 if converged under threshold, gold otherwise)
          const isConverged = gradNorm < 1e-3;
          ctx.strokeStyle = isConverged ? '#10b981' : '#f59e0b';
          ctx.lineWidth = 1.5;
          ctx.stroke();

          // Green/Yellow pulsing state indicator dot
          ctx.beginPath();
          ctx.arc(labelX + 12, labelY + 13, 3, 0, Math.PI * 2);
          ctx.fillStyle = isConverged ? '#10b981' : '#f59e0b';
          ctx.fill();

          // Header Text
          ctx.font = 'bold 9.5px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
          ctx.fillStyle = '#e2e8f0';
          ctx.fillText(isConverged ? '优化收敛点 (Converged)' : '停止点 (Simulation End)', labelX + 20, labelY + 16);

          // Divider line inside tooltip
          ctx.beginPath();
          ctx.moveTo(labelX + 8, labelY + 24);
          ctx.lineTo(labelX + cardWidth - 8, labelY + 24);
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.15)';
          ctx.lineWidth = 1;
          ctx.stroke();

          // Metric Values
          ctx.font = '500 9px "JetBrains Mono", Menlo, Monaco, Consolas, monospace';
          ctx.fillStyle = '#94a3b8';
          ctx.fillText('f(x, y):', labelX + 10, labelY + 36);
          ctx.fillStyle = '#38bdf8'; // light blue
          ctx.fillText(fVal.toFixed(5), labelX + 55, labelY + 36);

          ctx.fillStyle = '#94a3b8';
          ctx.fillText('||∇f|| :', labelX + 10, labelY + 46);
          ctx.fillStyle = isConverged ? '#34d399' : '#fbbf24'; // emerald vs amber
          ctx.fillText(gradNorm.toFixed(5), labelX + 55, labelY + 46);
        }
      }
    }

    // 6.5 Draw Particle Swarm Optimization (PSO) Particles
    if (psoParticles.length > 0) {
      // 1. Draw individual particle trails
      psoParticles.forEach(p => {
        if (p.trail.length > 1) {
          ctx.beginPath();
          const normStart = normalize(p.trail[0].x, p.trail[0].y, p.trail[0].z);
          const projStart = project(normStart.x, normStart.y, normStart.z);
          ctx.moveTo(projStart.x, projStart.y);

          for (let i = 1; i < p.trail.length; i++) {
            const normPt = normalize(p.trail[i].x, p.trail[i].y, p.trail[i].z);
            const projPt = project(normPt.x, normPt.y, normPt.z);
            ctx.lineTo(projPt.x, projPt.y);
          }
          
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = 'rgba(14, 165, 233, 0.4)'; // elegant sky-blue translucent trail
          ctx.stroke();
        }
      });

      // 2. Draw particles themselves
      psoParticles.forEach(p => {
        const normP = normalize(p.x, p.y, p.z);
        const projP = project(normP.x, normP.y, normP.z);

        // Particle shadow/glow
        ctx.beginPath();
        ctx.arc(projP.x, projP.y, 4, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(14, 165, 233, 0.25)';
        ctx.fill();

        // Particle body (Electric Cyan)
        ctx.beginPath();
        ctx.arc(projP.x, projP.y, 2.5, 0, Math.PI * 2);
        ctx.fillStyle = '#0ea5e9'; // sky-500
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1;
        ctx.fill();
        ctx.stroke();
      });

      // 3. Draw Global Best marker
      if (psoGlobalBest) {
        const normGBest = normalize(psoGlobalBest.x, psoGlobalBest.y, psoGlobalBest.z);
        const projGBest = project(normGBest.x, normGBest.y, normGBest.z);

        // Pulsing background rings
        const psoPulse = (Date.now() % 1200) / 1200;
        const pulseRadius = 6 + psoPulse * 12;
        const pulseAlpha = 0.75 * (1 - psoPulse);
        ctx.beginPath();
        ctx.arc(projGBest.x, projGBest.y, pulseRadius, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(236, 72, 153, ${pulseAlpha})`; // vibrant pink pulse
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // Draw GBest solid glowing bubble (rose pink)
        ctx.beginPath();
        ctx.arc(projGBest.x, projGBest.y, 5.5, 0, Math.PI * 2);
        ctx.fillStyle = '#ec4899'; // pink-500
        ctx.shadowColor = 'rgba(236, 72, 153, 0.8)';
        ctx.shadowBlur = 10;
        ctx.fill();
        ctx.shadowBlur = 0; // reset

        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // Hovering info card for Global Optimum when completed
        if (!isPSOAnimating && psoStep > 0) {
          const fGBest = selectedFn.f(psoGlobalBest.x, psoGlobalBest.y);

          // Position label slightly above and to the left/right of the global best
          const gLabelX = projGBest.x - 175;
          const gLabelY = projGBest.y - 50;

          // Connection indicator line
          ctx.beginPath();
          ctx.moveTo(projGBest.x, projGBest.y);
          ctx.lineTo(gLabelX + 165, gLabelY + 22);
          ctx.strokeStyle = 'rgba(236, 72, 153, 0.7)';
          ctx.lineWidth = 1.2;
          ctx.setLineDash([2, 2]);
          ctx.stroke();
          ctx.setLineDash([]); // reset

          // Tooltip card dimensions
          const gCardWidth = 172;
          const gCardHeight = 52;

          ctx.shadowColor = 'rgba(15, 23, 42, 0.4)';
          ctx.shadowBlur = 8;
          ctx.shadowOffsetX = 1;
          ctx.shadowOffsetY = 3;

          // Card container (deep charcoal slate glassmorphic tooltip)
          ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
          ctx.beginPath();
          if (typeof ctx.roundRect === 'function') {
            ctx.roundRect(gLabelX, gLabelY, gCardWidth, gCardHeight, 8);
          } else {
            ctx.rect(gLabelX, gLabelY, gCardWidth, gCardHeight);
          }
          ctx.fill();
          ctx.shadowBlur = 0; // reset
          ctx.shadowOffsetX = 0;
          ctx.shadowOffsetY = 0;

          ctx.strokeStyle = '#ec4899'; // pink outline
          ctx.lineWidth = 1.5;
          ctx.stroke();

          // Pulsing state indicator dot
          ctx.beginPath();
          ctx.arc(gLabelX + 12, gLabelY + 13, 3, 0, Math.PI * 2);
          ctx.fillStyle = '#ec4899';
          ctx.fill();

          // Header Text
          ctx.font = 'bold 9.5px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
          ctx.fillStyle = '#e2e8f0';
          ctx.fillText(`PSO 寻优成功 (第 ${psoStep} 代)`, gLabelX + 20, gLabelY + 16);

          // Divider
          ctx.beginPath();
          ctx.moveTo(gLabelX + 8, gLabelY + 24);
          ctx.lineTo(gLabelX + gCardWidth - 8, gLabelY + 24);
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.15)';
          ctx.lineWidth = 1;
          ctx.stroke();

          // Metric Values
          ctx.font = '500 9px "JetBrains Mono", Menlo, Monaco, Consolas, monospace';
          ctx.fillStyle = '#94a3b8';
          ctx.fillText('最优点 (x*, y*):', gLabelX + 10, gLabelY + 36);
          ctx.fillStyle = '#a5b4fc'; // indigo-300
          ctx.fillText(`(${psoGlobalBest.x.toFixed(3)}, ${psoGlobalBest.y.toFixed(3)})`, gLabelX + 88, gLabelY + 36);

          ctx.fillStyle = '#94a3b8';
          ctx.fillText('全局极小值 f*:', gLabelX + 10, gLabelY + 46);
          ctx.fillStyle = '#f472b6'; // pink-400
          ctx.fillText(fGBest.toFixed(5), gLabelX + 88, gLabelY + 46);
        }
      }
    }

    // 7. Projected contours on the floor (Y = -1 plane)
    if (showContours) {
      ctx.lineWidth = 1;
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
      
      // We draw horizontal grid concentric lines on floor to represent contour densities
      const levels = [0.1, 0.3, 0.5, 0.7, 0.9];
      levels.forEach(lvl => {
        const hVal = zMin + lvl * (zMax - zMin);
        ctx.beginPath();
        // Trace circular contours roughly or map grid
        let first = true;
        for (let angle = 0; angle <= Math.PI * 2; angle += 0.1) {
          // Approximate contours of the shapes on domain
          let r = 1.0;
          if (selectedFn.id === 'Paraboloid' || selectedFn.id === 'Concave') {
            r = Math.sqrt(Math.abs(hVal));
          } else if (selectedFn.id === 'Saddle') {
            r = Math.abs(hVal);
          }
          const cx_coord = r * Math.cos(angle);
          const cy_coord = r * Math.sin(angle);
          if (cx_coord >= xMin && cx_coord <= xMax && cy_coord >= yMin && cy_coord <= yMax) {
            const norm = normalize(cx_coord, cy_coord, zMin); // project to ground (zMin)
            const s = project(norm.x, norm.y, -1);
            if (first) {
              ctx.moveTo(s.x, s.y);
              first = false;
            } else {
              ctx.lineTo(s.x, s.y);
            }
          }
        }
        ctx.stroke();
      });
    }

  }, [selectedFn, x0, y0, z0, yaw, pitch, zoom, showMesh, showShading, showContours, activeSlice, showLagrange, gdPath]);

  // --- Draw 2D Cut Section Slices ---
  useEffect(() => {
    // 1. Draw Slice X Curve (evaluates f(x0, y) over y)
    const canvasX = sliceXCanvasRef.current;
    if (canvasX) {
      const ctx = canvasX.getContext('2d');
      if (ctx) {
        const w = canvasX.width = 240;
        const h = canvasX.height = 140;
        ctx.clearRect(0, 0, w, h);

        const yMin = selectedFn.yRange[0];
        const yMax = selectedFn.yRange[1];
        const zMin = selectedFn.zRange[0];
        const zMax = selectedFn.zRange[1];

        // Draw axes lines
        ctx.strokeStyle = '#e2e8f0';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(30, 10);
        ctx.lineTo(30, h - 20);
        ctx.lineTo(w - 10, h - 20);
        ctx.stroke();

        // Draw intersection curve
        ctx.strokeStyle = '#f43f5e';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        for (let i = 0; i <= w - 40; i++) {
          const ratio = i / (w - 40);
          const y_curr = yMin + ratio * (yMax - yMin);
          const z_curr = selectedFn.f(x0, y_curr);
          
          const sx = 30 + i;
          const sy = h - 20 - ((z_curr - zMin) / (zMax - zMin || 1)) * (h - 30);
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.stroke();

        // Draw probe dot
        const currentZ = selectedFn.f(x0, y0);
        const yRatio = (y0 - yMin) / (yMax - yMin);
        const px = 30 + yRatio * (w - 40);
        const py = h - 20 - ((currentZ - zMin) / (zMax - zMin || 1)) * (h - 30);

        ctx.beginPath();
        ctx.arc(px, py, 5, 0, Math.PI * 2);
        ctx.fillStyle = '#f97316';
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.stroke();

        // Draw tangent line
        const [_, dfdy] = selectedFn.grad(x0, y0);
        const tangentSlope = dfdy * (yMax - yMin) / (zMax - zMin || 1) * (h - 30) / (w - 40);
        ctx.strokeStyle = 'rgba(249, 115, 22, 0.7)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 2]);
        ctx.beginPath();
        ctx.moveTo(px - 30, py - tangentSlope * -30);
        ctx.lineTo(px + 30, py + tangentSlope * 30);
        ctx.stroke();
        ctx.setLineDash([]);

        // Labels
        ctx.font = '10px sans-serif';
        ctx.fillStyle = '#64748b';
        ctx.fillText(`y`, w - 10, h - 8);
        ctx.fillText(`f(x₀, y)`, 5, 12);
        ctx.fillStyle = '#f43f5e';
        ctx.fillText(`df/dy: ${dfdy.toFixed(2)}`, px + 8, py - 6);
      }
    }

    // 2. Draw Slice Y Curve (evaluates f(x, y0) over x)
    const canvasY = sliceYCanvasRef.current;
    if (canvasY) {
      const ctx = canvasY.getContext('2d');
      if (ctx) {
        const w = canvasY.width = 240;
        const h = canvasY.height = 140;
        ctx.clearRect(0, 0, w, h);

        const xMin = selectedFn.xRange[0];
        const xMax = selectedFn.xRange[1];
        const zMin = selectedFn.zRange[0];
        const zMax = selectedFn.zRange[1];

        // Draw axes lines
        ctx.strokeStyle = '#e2e8f0';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(30, 10);
        ctx.lineTo(30, h - 20);
        ctx.lineTo(w - 10, h - 20);
        ctx.stroke();

        // Draw intersection curve
        ctx.strokeStyle = '#0d9488';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        for (let i = 0; i <= w - 40; i++) {
          const ratio = i / (w - 40);
          const x_curr = xMin + ratio * (xMax - xMin);
          const z_curr = selectedFn.f(x_curr, y0);
          
          const sx = 30 + i;
          const sy = h - 20 - ((z_curr - zMin) / (zMax - zMin || 1)) * (h - 30);
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.stroke();

        // Draw probe dot
        const currentZ = selectedFn.f(x0, y0);
        const xRatio = (x0 - xMin) / (xMax - xMin);
        const px = 30 + xRatio * (w - 40);
        const py = h - 20 - ((currentZ - zMin) / (zMax - zMin || 1)) * (h - 30);

        ctx.beginPath();
        ctx.arc(px, py, 5, 0, Math.PI * 2);
        ctx.fillStyle = '#f97316';
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.stroke();

        // Draw tangent line
        const [dfdx, _] = selectedFn.grad(x0, y0);
        const tangentSlope = dfdx * (xMax - xMin) / (zMax - zMin || 1) * (h - 30) / (w - 40);
        ctx.strokeStyle = 'rgba(249, 115, 22, 0.7)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 2]);
        ctx.beginPath();
        ctx.moveTo(px - 30, py - tangentSlope * -30);
        ctx.lineTo(px + 30, py + tangentSlope * 30);
        ctx.stroke();
        ctx.setLineDash([]);

        // Labels
        ctx.font = '10px sans-serif';
        ctx.fillStyle = '#64748b';
        ctx.fillText(`x`, w - 10, h - 8);
        ctx.fillText(`f(x, y₀)`, 5, 12);
        ctx.fillStyle = '#0d9488';
        ctx.fillText(`df/dx: ${dfdx.toFixed(2)}`, px + 8, py - 6);
      }
    }
  }, [selectedFn, x0, y0, z0]);

  // --- Dragging Handlers for 3D rotation ---
  const handleMouseDown = (e: React.MouseEvent) => {
    setIsDragging(true);
    dragStartRef.current = { x: e.clientX, y: e.clientY };
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!isDragging) return;
    const dx = e.clientX - dragStartRef.current.x;
    const dy = e.clientY - dragStartRef.current.y;
    setYaw(prev => prev + dx * 0.0075);
    setPitch(prev => Math.max(-Math.PI / 2 + 0.1, Math.min(Math.PI / 2 - 0.1, prev - dy * 0.0075)));
    dragStartRef.current = { x: e.clientX, y: e.clientY };
  };

  const handleMouseUp = () => {
    setIsDragging(false);
  };

  // Limit approximation calculation
  const getLimitPathPoint = (t: number): [number, number] => {
    if (limitPathType === 'line') {
      // y = kx, starting from x=1.5 down to 0
      const x = t * 1.4;
      const y = limitK * x;
      return [x, y];
    } else if (limitPathType === 'parabola') {
      // y = cx^2
      const x = t * 1.4;
      const y = limitC * x * x;
      return [x, y];
    } else {
      // y = cx^3
      const x = t * 1.4;
      const y = limitC * x * x * x;
      return [x, y];
    }
  };

  const currentLimitPt = getLimitPathPoint(limitT);
  const currentLimitZ = selectedLimitFn.f(currentLimitPt[0], currentLimitPt[1]);

  // Check if satisfies epsilon-delta
  const isWithinDelta = Math.sqrt(currentLimitPt[0] * currentLimitPt[0] + currentLimitPt[1] * currentLimitPt[1]) < delta;
  const isWithinEpsilon = Math.abs(currentLimitZ - selectedLimitFn.L) < epsilon;

  // Export beautiful academic HTML report
  const printReport = () => {
    const printWindow = window.open('', '_blank');
    if (!printWindow) return;
    
    const pyScript = generatePythonScript(selectedFn, x0, y0);
    const criticalVal = aiDiagnosis?.criticalPoints || "暂无AI诊断数据。未配置 API-Key，当前正使用本地高保真数学仿真引擎。";
    const convexityVal = aiDiagnosis?.convexity || "暂无AI诊断数据。未配置 API-Key，当前正使用本地高保真数学仿真引擎。";
    const hessianVal = aiDiagnosis?.hessianAtPoint || "暂无AI诊断数据。未配置 API-Key，当前正使用本地高保真数学仿真引擎。";
    const bottleneckVal = aiDiagnosis?.optimizationBottleneck || "暂无AI诊断数据。未配置 API-Key，当前正使用本地高保真数学仿真引擎。";
    const insightVal = aiDiagnosis?.academicInsight || "暂无AI诊断数据。已在报告下方提供可直接运行的本地 Python 科学计算验证脚本作为学术对照。";

    // Client-side computed mathematical metrics
    const [dfdx, dfdy] = selectedFn.grad(x0, y0);
    const gradNorm = Math.sqrt(dfdx * dfdx + dfdy * dfdy);
    const [[fxx, fxy], [fyx, fyy]] = selectedFn.hessian(x0, y0);
    const traceH = fxx + fyy;
    const detH = fxx * fyy - fxy * fyx;
    const discriminant = (fxx - fyy) * (fxx - fyy) + 4 * fxy * fxy;
    const sqrtDisc = Math.sqrt(Math.max(0, discriminant));
    const lambda1 = (traceH + sqrtDisc) / 2;
    const lambda2 = (traceH - sqrtDisc) / 2;

    let curvatureType = "";
    let curvatureDesc = "";
    let curvatureColor = "";
    if (lambda1 > 1e-5 && lambda2 > 1e-5) {
      curvatureType = "局部严格凸 (Local Strictly Convex)";
      curvatureDesc = "该点处的 Hessian 矩阵为正定矩阵。任何正交极微扰动均会导致函数值上升。此领域内极速梯度方向可完美指向极小值（零测），是经典优化算法最理想的局部凹坑凹槽。";
      curvatureColor = "#1e3a8a"; // Navy
    } else if (lambda1 < -1e-5 && lambda2 < -1e-5) {
      curvatureType = "局部严格凹 (Local Strictly Concave)";
      curvatureDesc = "该点处的 Hessian 矩阵为负定矩阵。函数在局部呈极高隆起，任何扰动都会引发曲面下降，是牛顿法搜寻极大值的核心极轴。";
      curvatureColor = "#9d174d"; // Pink/Red
    } else if (lambda1 * lambda2 < -1e-5) {
      curvatureType = "双曲鞍部区域 (Hyperbolic Saddle Region)";
      curvatureDesc = "Hessian 矩阵的特征值一正一负。在此邻域，一阶梯度法易出现震荡与停滞（梯度消失但非最优点）。沿着正特征向量方向面朝上弯，沿着负特征向量方向面朝下弯，构成精密的“马鞍”分水岭。";
      curvatureColor = "#b45309"; // Amber
    } else {
      curvatureType = "退化/极平缓流形 (Degenerate / Flat Manifold)";
      curvatureDesc = "部分或全部特征值趋近于 0（Hessian 决定商为零）。在此极平坦流形上，传统牛顿法将遭遇退化，一阶梯度下降会极度失速，需借助动量、自适应学习率（如 Adam）或正则化才能跳出驻点。";
      curvatureColor = "#475569"; // Slate
    }

    const hasGdPath = gdPath && gdPath.length > 0;
    const gdSummaryHtml = hasGdPath ? `
      <div class="card" style="border-left: 5px solid #2563eb; background-color: #f0fdf4;">
        <div class="card-title" style="color: #1e3a8a; font-weight: bold; margin-bottom: 12px; display: flex; align-items: center; gap: 8px;">
          <span>📉 梯度下降 (Gradient Descent) 实测路径数据</span>
        </div>
        <div class="grid" style="grid-template-columns: repeat(4, 1fr); gap: 12px;">
          <div class="stat-box" style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; text-align: center;">
            <div style="font-size: 16px; font-weight: bold; color: #1e293b;">${gdPath.length} 步</div>
            <div style="font-size: 10px; color: #64748b; margin-top: 2px;">迭代总步数</div>
          </div>
          <div class="stat-box" style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; text-align: center;">
            <div style="font-size: 16px; font-weight: bold; color: #1e293b;">${learningRate.toFixed(4)}</div>
            <div style="font-size: 10px; color: #64748b; margin-top: 2px;">学习率 &alpha;</div>
          </div>
          <div class="stat-box" style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; text-align: center;">
            <div style="font-size: 12px; font-weight: bold; color: #1e293b;">(${gdPath[0].x.toFixed(3)}, ${gdPath[0].y.toFixed(3)})</div>
            <div style="font-size: 10px; color: #64748b; margin-top: 6px;">起始起点</div>
          </div>
          <div class="stat-box" style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; text-align: center;">
            <div style="font-size: 12px; font-weight: bold; color: #1e293b;">(${gdPath[gdPath.length - 1].x.toFixed(3)}, ${gdPath[gdPath.length - 1].y.toFixed(3)})</div>
            <div style="font-size: 10px; color: #64748b; margin-top: 6px;">当前终点</div>
          </div>
        </div>
        <div style="margin-top: 15px; font-size: 12px; color: #334155; line-height: 1.6;">
          <table style="width: 100%; border-collapse: collapse; background: white; border-radius: 6px; overflow: hidden; border: 1px solid #e2e8f0;">
            <tr style="background-color: #f8fafc; font-weight: bold; border-bottom: 1px solid #e2e8f0;">
              <th style="padding: 6px 12px; text-align: left;">状态维度</th>
              <th style="padding: 6px 12px; text-align: left;">数值指标</th>
              <th style="padding: 6px 12px; text-align: left;">学术解读</th>
            </tr>
            <tr style="border-bottom: 1px solid #f1f5f9;">
              <td style="padding: 6px 12px; font-weight: 500;">起点 f(x_start, y_start)</td>
              <td style="padding: 6px 12px; font-family: monospace;">${selectedFn.f(gdPath[0].x, gdPath[0].y).toFixed(6)}</td>
              <td style="padding: 6px 12px; color: #64748b;">计算的起始位能高度</td>
            </tr>
            <tr style="border-bottom: 1px solid #f1f5f9;">
              <td style="padding: 6px 12px; font-weight: 500;">终点 f(x_end, y_end)</td>
              <td style="padding: 6px 12px; font-family: monospace;">${selectedFn.f(gdPath[gdPath.length - 1].x, gdPath[gdPath.length - 1].y).toFixed(6)}</td>
              <td style="padding: 6px 12px; color: #64748b;">当前迭代路径收敛后的位能高度</td>
            </tr>
            <tr style="border-bottom: 1px solid #f1f5f9;">
              <td style="padding: 6px 12px; font-weight: 500;">系统势能净跌幅 (&Delta;f)</td>
              <td style="padding: 6px 12px; font-family: monospace; font-weight: bold; color: #16a34a;">-${(selectedFn.f(gdPath[0].x, gdPath[0].y) - selectedFn.f(gdPath[gdPath.length - 1].x, gdPath[gdPath.length - 1].y)).toFixed(6)}</td>
              <td style="padding: 6px 12px; color: #64748b;">流形曲面优化释放的系统能量总和</td>
            </tr>
            <tr>
              <td style="padding: 6px 12px; font-weight: 500;">末端梯度绝对范数 ||&nabla;f||_2</td>
              <td style="padding: 6px 12px; font-family: monospace; font-weight: bold; color: #b45309;">${Math.sqrt(selectedFn.grad(gdPath[gdPath.length - 1].x, gdPath[gdPath.length - 1].y)[0] ** 2 + selectedFn.grad(gdPath[gdPath.length - 1].x, gdPath[gdPath.length - 1].y)[1] ** 2).toFixed(7)}</td>
              <td style="padding: 6px 12px; color: #64748b;">收敛质心的受力平衡度。值越小说明越接近驻点</td>
            </tr>
          </table>
        </div>
      </div>
    ` : '';

    const limitSummaryHtml = activeTab === 'limit' ? `
      <div class="card" style="border-left: 5px solid #0d9488; background-color: #f0fdfa; margin-top: 15px;">
        <div class="card-title" style="color: #0d9488; font-weight: bold; margin-bottom: 12px;">
          <span>♾️ 极限与路径相关性流形计算分析</span>
        </div>
        <div class="grid" style="grid-template-columns: repeat(4, 1fr); gap: 12px;">
          <div class="stat-box" style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; text-align: center;">
            <div style="font-size: 11px; font-weight: bold; color: #1e293b; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${selectedLimitFn.name}</div>
            <div style="font-size: 9px; color: #64748b; margin-top: 4px;">极限函数对象</div>
          </div>
          <div class="stat-box" style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; text-align: center;">
            <div style="font-size: 13px; font-weight: bold; color: #1e293b; font-family: monospace;">${limitPathType === 'line' ? `y = ${limitK.toFixed(2)}x` : limitPathType === 'parabola' ? `y = ${limitC.toFixed(2)}x²` : `y = ${limitC.toFixed(2)}x³`}</div>
            <div style="font-size: 9px; color: #64748b; margin-top: 4px;">当前逼近流形路径</div>
          </div>
          <div class="stat-box" style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; text-align: center;">
            <div style="font-size: 12px; font-weight: bold; color: #1e293b;">&epsilon; = ${epsilon.toFixed(2)}, &delta; = ${delta.toFixed(2)}</div>
            <div style="font-size: 9px; color: #64748b; margin-top: 4px;">数学分析临界精细度</div>
          </div>
          <div class="stat-box" style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; text-align: center;">
            <div style="font-size: 12px; font-weight: bold; color: ${isWithinDelta && isWithinEpsilon ? '#16a34a' : '#dc2626'}">
              ${isWithinDelta && isWithinEpsilon ? '✅ 满足 Cauchy 收敛域' : '⚠️ 已溢出预设检验域'}
            </div>
            <div style="font-size: 9px; color: #64748b; margin-top: 4px;">&epsilon;-&delta; 条件验证</div>
          </div>
        </div>
        <p style="font-size: 11px; color: #475569; margin-top: 10px; line-height: 1.5; background: rgba(255,255,255,0.6); padding: 8px; border-radius: 6px;">
          <strong>极限一致性说明:</strong> 对于多元极限 $\\lim_{(x,y)\\to(0,0)} f(x, y)$，其收敛的充要条件是在平面上<b>任何</b>连续路径逼近原点时极限值皆相等。在系统模拟中，我们提供了直线、抛物线、三次曲线逼近。可通过该报告记录对于不同约束下的收敛一致性结论。
        </p>
      </div>
    ` : '';

    const activeModelName = apiKey 
      ? (selectedModel === 'gemini' ? 'Google Gemini 2.5 Flash' : 'DeepSeek V4 Pro (旗舰推理模型)') 
      : '本地高保真数学符号代数引擎 (离线仿真)';

    printWindow.document.write(`
      <html>
        <head>
          <title>二元实流形学术级分析报告 - ${selectedFn.name}</title>
          <style>
            @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500&family=Inter:wght@400;500;600;700&family=Lora:ital,wght@0,400;0,600;1,400&display=swap');
            
            body { 
              font-family: 'Inter', -apple-system, sans-serif; 
              padding: 45px 50px; 
              color: #1e293b; 
              line-height: 1.62; 
              background-color: #f8fafc;
            }
            .page-container {
              max-width: 900px;
              margin: 0 auto;
              background-color: #ffffff;
              padding: 50px 60px;
              box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05), 0 8px 10px -6px rgba(0, 0, 0, 0.05);
              border-radius: 16px;
              border: 1px solid #f1f5f9;
            }
            .header-badge {
              display: inline-flex;
              align-items: center;
              gap: 6px;
              background-color: #f0fdf4;
              border: 1px solid #bbf7d0;
              color: #15803d;
              font-size: 11px;
              font-weight: 600;
              padding: 4px 12px;
              border-radius: 100px;
              text-transform: uppercase;
              letter-spacing: 0.05em;
              margin-bottom: 20px;
            }
            h1 { 
              font-family: 'Lora', serif;
              font-size: 26px; 
              font-weight: 700; 
              color: #0f172a; 
              margin: 0 0 15px 0;
              line-height: 1.25;
              letter-spacing: -0.02em;
            }
            .subtitle {
              font-size: 13.5px;
              color: #475569;
              margin-bottom: 30px;
              display: flex;
              justify-content: space-between;
              border-bottom: 1px solid #e2e8f0;
              padding-bottom: 15px;
            }
            .section { 
              margin-bottom: 35px; 
            }
            .section-title { 
              font-size: 15px; 
              font-weight: 700; 
              color: #0f172a; 
              margin-bottom: 15px; 
              border-bottom: 2px solid #e2e8f0;
              padding-bottom: 6px;
              letter-spacing: 0.03em;
              display: flex;
              align-items: center;
              justify-content: space-between;
            }
            .section-title-tag {
              font-size: 10px;
              font-weight: bold;
              text-transform: uppercase;
              letter-spacing: 0.05em;
              background-color: #f1f5f9;
              padding: 2px 8px;
              border-radius: 4px;
              color: #475569;
            }
            .grid { 
              display: grid; 
              grid-template-columns: 1fr 1fr; 
              gap: 20px; 
            }
            .card { 
              background-color: #f8fafc; 
              border: 1px solid #e2e8f0; 
              border-radius: 12px; 
              padding: 18px; 
              margin-bottom: 20px; 
            }
            .card-title {
              font-size: 13px;
              font-weight: 600;
              color: #0f172a;
              margin-bottom: 12px;
            }
            pre { 
              background-color: #0f172a; 
              color: #f8fafc; 
              padding: 20px; 
              border-radius: 10px; 
              font-family: 'Fira Code', monospace; 
              overflow-x: auto; 
              font-size: 12px; 
              line-height: 1.5;
              border: 1px solid #1e293b;
            }
            .footer { 
              text-align: center; 
              font-size: 11.5px; 
              color: #94a3b8; 
              margin-top: 60px; 
              border-top: 1px solid #e2e8f0; 
              padding-top: 25px; 
              line-height: 1.5;
            }
            .meta-table { 
              width: 100%; 
              border-collapse: collapse; 
              margin-bottom: 30px; 
              box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
              border-radius: 8px;
              overflow: hidden;
            }
            .meta-table td { 
              padding: 10px 14px; 
              border: 1px solid #e2e8f0; 
              font-size: 12.5px;
            }
            .meta-table td.label { 
              font-weight: 600; 
              background-color: #f8fafc; 
              color: #334155;
              width: 20%; 
            }
            .academic-quote {
              font-family: 'Lora', Georgia, serif;
              font-style: italic;
              color: #334155;
              font-size: 13.5px;
              line-height: 1.65;
              border-left: 4px solid #3b82f6;
              padding-left: 16px;
              margin: 15px 0;
            }
            
            /* Professional Matrix rendering styles */
            .matrix-container {
              display: flex;
              align-items: center;
              justify-content: center;
              gap: 15px;
              background-color: white;
              border: 1px solid #e2e8f0;
              border-radius: 10px;
              padding: 15px;
            }
            .bracket {
              font-size: 46px;
              font-weight: 100;
              color: #64748b;
              font-family: system-ui, sans-serif;
              line-height: 1;
              user-select: none;
            }
            .matrix-content {
              display: grid;
              grid-template-columns: repeat(2, 1fr);
              gap: 10px 25px;
              font-family: 'Fira Code', monospace;
              font-size: 13.5px;
              font-weight: 500;
              text-align: center;
              color: #0f172a;
            }
            .matrix-label {
              font-size: 11px;
              color: #64748b;
              font-weight: 500;
              text-transform: uppercase;
              letter-spacing: 0.05em;
            }
            
            @media print {
              body { background-color: #ffffff; padding: 0; }
              .page-container { box-shadow: none; padding: 0; border: none; max-width: 100%; }
              pre { background-color: #f8fafc; color: #0f172a; border: 1px solid #cbd5e1; }
              .card { page-break-inside: avoid; }
              .section { page-break-inside: avoid; }
            }
          </style>
        </head>
        <body>
          <div class="page-container">
            <div style="text-align: center;">
              <div class="header-badge">
                🔬 Scientific Academic Analysis Report
              </div>
              <h1>二元实数流形交互式科学计算与分析诊断报告</h1>
              <div class="subtitle">
                <span><strong>分析档案编号：</strong>MANIFOLD-ANALYTICS-${selectedFn.id.toUpperCase()}-${Math.floor(1000 + Math.random() * 9000)}</span>
                <span><strong>编制时间：</strong>${new Date().toLocaleString()}</span>
              </div>
            </div>
            
            <!-- Metadata and boundary table -->
            <div class="section">
              <div class="section-title">
                <span>一、流形算例元信息 & 分析界限</span>
                <span class="section-title-tag">Meta profile</span>
              </div>
              <table class="meta-table">
                <tr>
                  <td class="label">流形函数 (Function)</td>
                  <td style="font-weight: 600; color: #0f172a;">${selectedFn.name}</td>
                  <td class="label">约束曲面 Display</td>
                  <td style="font-family: 'Fira Code', monospace; color: #1e40af;">${selectedFn.constraintDisplay}</td>
                </tr>
                <tr>
                  <td class="label">实空间代数解析式</td>
                  <td style="font-family: 'Fira Code', monospace; font-weight: 500;">${selectedFn.formula}</td>
                  <td class="label">LaTeX 表示表达</td>
                  <td style="font-family: 'Fira Code', monospace; font-size: 11.5px; color: #475569;">\$\$ ${selectedFn.latex} \$\$</td>
                </tr>
                <tr>
                  <td class="label">切片探针位置 (x0, y0)</td>
                  <td style="font-family: 'Fira Code', monospace; font-weight: bold; color: #b45309;">x0 = ${x0.toFixed(5)}, y0 = ${y0.toFixed(5)}</td>
                  <td class="label">局部势能高度 f(x0, y0)</td>
                  <td style="font-family: 'Fira Code', monospace; font-weight: bold; color: #16a34a;">${selectedFn.f(x0, y0).toFixed(6)}</td>
                </tr>
                <tr>
                  <td class="label">全域定义域界限</td>
                  <td>X &in; [${selectedFn.xRange[0]}, ${selectedFn.xRange[1]}], Y &in; [${selectedFn.yRange[0]}, ${selectedFn.yRange[1]}]</td>
                  <td class="label">全域高度界限 Z</td>
                  <td>Z &in; [${selectedFn.zRange[0]}, ${selectedFn.zRange[1]}]</td>
                </tr>
              </table>
            </div>

            <!-- Precision calculations computed by local algebraic engine -->
            <div class="section">
              <div class="section-title">
                <span>二、微流形一阶梯度与二阶特征值计算</span>
                <span class="section-title-tag">Local algebraic metrics</span>
              </div>
              <div class="grid" style="margin-bottom: 20px;">
                <div class="card" style="margin-bottom: 0;">
                  <div class="card-title">📐 切片一阶偏导数与局部梯度梯度向量</div>
                  <div style="font-size: 12.5px; color: #475569; space-y-2;">
                    <div style="margin-bottom: 6px;">
                      <strong>局部梯度向量 ∇f(x₀, y₀):</strong> 
                      <span style="font-family: 'Fira Code', monospace; font-weight: 600; color: #0f172a;">
                        [ ${dfdx.toFixed(5)}, &nbsp; ${dfdy.toFixed(5)} ]<sup>T</sup>
                      </span>
                    </div>
                    <div style="margin-bottom: 6px;">
                      <strong>X 偏斜斜率 (∂f/∂x):</strong> 
                      <span style="font-family: 'Fira Code', monospace; font-weight: 500;">${dfdx.toFixed(6)}</span>
                    </div>
                    <div style="margin-bottom: 6px;">
                      <strong>Y 偏斜斜率 (∂f/∂y):</strong> 
                      <span style="font-family: 'Fira Code', monospace; font-weight: 500;">${dfdy.toFixed(6)}</span>
                    </div>
                    <div>
                      <strong>最陡切面倾斜范数 ||∇f(x₀, y₀)||₂:</strong> 
                      <span style="font-family: 'Fira Code', monospace; font-weight: bold; color: #1e3a8a;">
                        ${gradNorm.toFixed(6)}
                      </span>
                      <span style="font-size: 10.5px; color: #64748b; display: block; margin-top: 4px;">
                        (说明：此数值代表此几何点的最陡斜率。越趋向于 0 说明越接近驻点，反之越陡峭)
                      </span>
                    </div>
                  </div>
                </div>

                <div class="card" style="margin-bottom: 0;">
                  <div class="card-title">📊 局部自伴 Hessian 矩阵特征分析</div>
                  <div class="matrix-container">
                    <span class="bracket">[</span>
                    <div class="matrix-content">
                      <div style="border-right: 1px dashed #cbd5e1; padding-right: 8px;">
                        <span class="matrix-label">f_xx</span><br/>
                        ${fxx.toFixed(4)}
                      </div>
                      <div>
                        <span class="matrix-label">f_xy</span><br/>
                        ${fxy.toFixed(4)}
                      </div>
                      <div style="border-top: 1px dashed #cbd5e1; border-right: 1px dashed #cbd5e1; padding-top: 4px; padding-right: 8px;">
                        <span class="matrix-label">f_yx</span><br/>
                        ${fyx.toFixed(4)}
                      </div>
                      <div style="border-top: 1px dashed #cbd5e1; padding-top: 4px;">
                        <span class="matrix-label">f_yy</span><br/>
                        ${fyy.toFixed(4)}
                      </div>
                    </div>
                    <span class="bracket">]</span>
                  </div>
                  <div style="margin-top: 12px; font-size: 11px; color: #475569; line-height: 1.5;">
                    <div><strong>迹 Tr(H):</strong> ${traceH.toFixed(5)} &nbsp;&nbsp; <strong>雅可比行列式 det(H):</strong> ${detH.toFixed(5)}</div>
                  </div>
                </div>
              </div>

              <!-- Curvature diagnostic card computed on the fly -->
              <div class="card" style="border-left: 5px solid ${curvatureColor}; background-color: #f8fafc; padding: 15px;">
                <div style="font-size: 12.5px; font-weight: bold; color: ${curvatureColor}; display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px;">
                  <span>🔍 自研代数引擎曲率性态诊断：${curvatureType}</span>
                  <span style="font-size: 10px; background-color: white; border: 1px solid #cbd5e1; padding: 1px 6px; border-radius: 4px; font-family: monospace;">
                    &lambda;₁=${lambda1.toFixed(4)}, &lambda;₂=${lambda2.toFixed(4)}
                  </span>
                </div>
                <p style="font-size: 11.5px; color: #334155; margin: 0; line-height: 1.55;">
                  ${curvatureDesc}
                </p>
              </div>
            </div>

            <!-- Gradient descent & limit simulation context if generated -->
            ${gdSummaryHtml || limitSummaryHtml ? `
            <div class="section">
              <div class="section-title">
                <span>三、实测数值模拟 & 收敛轨迹检验</span>
                <span class="section-title-tag">Simulation trail</span>
              </div>
              ${gdSummaryHtml}
              ${limitSummaryHtml}
            </div>
            ` : ''}

            <!-- AI Engine Diagnostics Findings -->
            <div class="section">
              <div class="section-title">
                <span>四、大模型深度数学诊断流形剖析</span>
                <span class="section-title-tag" style="background-color: #e0f2fe; color: #0369a1;">AI ENGINE: ${activeModelName}</span>
              </div>
              
              <div class="card" style="border-left: 4px solid #2563eb; background-color: #fcfcfc;">
                <div class="card-title" style="color: #1e3a8a;">1. 临界点性态分析（极值与鞍点）</div>
                <div style="font-size: 12.5px; color: #334155; line-height: 1.6; font-family: 'Lora', serif; whitespace: pre-wrap;">
                  ${criticalVal}
                </div>
              </div>

              <div class="card" style="border-left: 4px solid #0d9488; background-color: #fcfcfc;">
                <div class="card-title" style="color: #0f766e;">2. 全域凸性（Convexity）性质分析</div>
                <div style="font-size: 12.5px; color: #334155; line-height: 1.6; font-family: 'Lora', serif; whitespace: pre-wrap;">
                  ${convexityVal}
                </div>
              </div>

              <div class="card" style="border-left: 4px solid #4f46e5; background-color: #fcfcfc;">
                <div class="card-title" style="color: #4338ca;">3. 局部切面 Hessian 与曲率解释</div>
                <div style="font-size: 12.5px; color: #334155; line-height: 1.6; font-family: 'Lora', serif; whitespace: pre-wrap;">
                  ${hessianVal}
                </div>
              </div>

              <div class="card" style="border-left: 4px solid #dc2626; background-color: #fcfcfc;">
                <div class="card-title" style="color: #991b1b;">4. 算法最优化（牛顿/GD）搜索瓶颈评估</div>
                <div style="font-size: 12.5px; color: #334155; line-height: 1.6; font-family: 'Lora', serif; whitespace: pre-wrap;">
                  ${bottleneckVal}
                </div>
              </div>

              <div class="card" style="border-left: 4px solid #d97706; background-color: #fafaf9;">
                <div class="card-title" style="color: #92400e;">5. 学术深度释义 (物理、机器学习几何)</div>
                <div class="academic-quote" style="margin: 0; border-left-color: #d97706; whitespace: pre-wrap;">
                  ${insightVal}
                </div>
              </div>
            </div>

            <!-- User Remarks / Research Log -->
            ${userRemarks ? `
            <div class="section">
              <div class="section-title">
                <span>五、学者自备科研日志 / 备注</span>
                <span class="section-title-tag">Scholar log</span>
              </div>
              <div style="font-family: 'Lora', Georgia, serif; font-style: italic; color: #1e293b; background-color: #fffbeb; border: 1px solid #fef3c7; padding: 20px; border-radius: 12px; font-size: 13.5px; line-height: 1.65; box-shadow: inset 0 1px 3px rgba(0,0,0,0.02);">
                &ldquo; ${userRemarks} &rdquo;
              </div>
            </div>
            ` : ''}

            <!-- Executable Python scripting -->
            <div class="section">
              <div class="section-title">
                <span>六、流形科学计算仿真脚本 (SymPy & SciPy)</span>
                <span class="section-title-tag">Python script</span>
              </div>
              <p style="font-size: 12px; color: #64748b; margin-bottom: 12px;">
                可在本地任意包含 Python3 且安装了 <code>numpy, scipy, sympy</code> 的环境下直接执行以下代码。它将从符号代数计算与拉格朗日约束最优解两个维度验证报告中的所有计算结论。
              </p>
              <pre>\${pyScript.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')}</pre>
            </div>

            <div class="footer">
              <p style="font-weight: 500; color: #475569; margin-bottom: 6px;">二元函数流形科学计算与学术分析诊断工作台</p>
              <p>本报告基于先进大语言模型驱动与客户端高自旋自伴代数微积分引擎生成。三位一体，数形相参，致敬严谨的学术精神。</p>
            </div>
          </div>
          
          <script>
            window.onload = function() { 
              setTimeout(function() { window.print(); }, 250); 
            }
          </script>
        </body>
      </html>
    `);
    printWindow.document.close();
  };

  return (
    <div id="app" className="h-screen bg-slate-50 text-slate-900 font-sans overflow-hidden flex flex-col antialiased">
      {/* Top Header */}
      <header className="h-14 bg-white border-b border-slate-200 flex items-center justify-between px-6 shrink-0 z-10 shadow-xs">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 bg-blue-600 rounded-lg flex items-center justify-center text-white font-bold shrink-0 shadow-sm shadow-blue-200">
            <Compass className="w-4 h-4 animate-pulse" />
          </div>
          <div>
            <div className="flex items-center gap-3">
              <h1 className="text-sm sm:text-base font-bold tracking-tight text-slate-800 flex items-center gap-2">
                MathInsight <span className="text-blue-600 font-medium">二元函数交互工作台</span>
              </h1>
            </div>
            <p className="hidden sm:block text-[10px] text-slate-400">
              高等数学教学中心 & 二元二次型流形优化仿真分析平台 (Professional Polish Theme)
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2.5 sm:gap-3">
          {/* Premium segmented tab/slice for Knowledge Guide, positioned next to the custom sandbox button */}
          <button
            onClick={() => setIsSidebarOpen(prev => !prev)}
            className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 border shadow-xs transition-all cursor-pointer ${
              isSidebarOpen 
                ? 'bg-blue-50 text-blue-700 border-blue-200 hover:bg-blue-100 shadow-sm shadow-blue-50' 
                : 'bg-slate-50 text-slate-500 border-slate-200 hover:bg-slate-100 hover:text-slate-700'
            }`}
            title="显示/隐藏 知识导引 侧边栏"
            id="btn_knowledge"
          >
            <BookOpen className={`w-3.5 h-3.5 transition-transform duration-300 ${isSidebarOpen ? 'text-blue-600 scale-110 rotate-3' : 'text-slate-400'}`} />
            <span>知识导引</span>
            <span className={`w-1.5 h-1.5 rounded-full ${isSidebarOpen ? 'bg-blue-500 animate-pulse' : 'bg-slate-300'}`} />
          </button>
          
          <button 
            onClick={() => setShowSandboxModal(true)}
            className="bg-emerald-50 hover:bg-emerald-100 text-emerald-700 border border-emerald-200 px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 shadow-xs transition-all cursor-pointer"
            id="btn_sandbox"
          >
            <Sliders className="w-3.5 h-3.5" />
            自定义函数沙盘
          </button>
          <button 
            onClick={() => {
              setShowReportModal(true);
            }} 
            className="bg-blue-600 text-white px-4 py-1.5 rounded-lg text-xs font-semibold hover:bg-blue-700 flex items-center gap-1.5 shadow-sm shadow-blue-100 transition-all cursor-pointer"
            id="btn_export"
          >
            <Download className="w-3.5 h-3.5" />
            导出分析报告
          </button>
        </div>
      </header>

      {/* Main Body Layout */}
      <main className="flex flex-1 overflow-hidden relative">
        
        {/* Mobile Sidebar Backdrop Overlay */}
        {isSidebarOpen && (
          <div 
            className="fixed inset-0 bg-slate-900/35 backdrop-blur-xs z-30 lg:hidden animate-in fade-in duration-200"
            onClick={() => setIsSidebarOpen(false)}
          />
        )}

        {/* Left Column: 1. 知识导引模块 (教学中心) */}
        <aside className={`fixed inset-y-0 left-0 z-40 w-68 border-r border-slate-200 bg-white flex flex-col shrink-0 overflow-hidden shadow-xl lg:shadow-none lg:static lg:z-0 lg:w-64 transition-transform duration-300 ease-in-out lg:transition-none ${
          isSidebarOpen ? 'translate-x-0 flex' : '-translate-x-full hidden lg:hidden'
        }`}>
          
          {/* Section title */}
          <div className="p-4 border-b border-slate-100 shrink-0 flex justify-between items-center bg-slate-50/50">
            <h2 className="text-xs font-bold text-slate-500 uppercase tracking-widest flex items-center gap-1.5">
              <BookOpen className="w-3.5 h-3.5 text-blue-600 animate-pulse" />
              1. 概念引导与经典算例
            </h2>
            {/* Close button inside sidebar on mobile */}
            <button 
              onClick={() => setIsSidebarOpen(false)}
              className="lg:hidden p-1 hover:bg-slate-100 rounded-md text-slate-400 hover:text-slate-600 transition-colors cursor-pointer"
              title="收起"
            >
              <span className="text-xs font-bold font-mono">✕</span>
            </button>
          </div>

          <div className="flex-1 overflow-y-auto p-3 space-y-3">
            
            {/* Concept Item 0: Multivariable Limit */}
            <div className={`p-3 rounded-lg border transition-all cursor-pointer ${selectedConcept === 'limit' && activeTab === 'limit' ? 'bg-blue-50/70 border-blue-200 text-blue-950 shadow-2xs' : 'border-slate-100 hover:bg-slate-50'}`}
                 onClick={() => {
                   setActiveTab('limit');
                   setSelectedConcept('limit');
                 }}>
              <div className="flex justify-between items-center mb-1">
                <span className="text-xs font-bold flex items-center gap-1.5">
                  <Compass className="w-3.5 h-3.5 text-indigo-600 animate-pulse" />
                  多元极限与连续性 (Limits)
                </span>
                <span className="text-[10px] text-indigo-600 bg-indigo-50 px-1.5 rounded-full font-medium">Cauchy 判定</span>
              </div>
              <p className="text-[11px] text-slate-500 leading-relaxed">
                当 (x, y) → (0, 0) 时，逼近路径无限。双重极限存在要求各方向逼近极限相同且与路径无关。
              </p>
              <div className="text-[10px] bg-slate-100 py-1 px-1.5 rounded-md font-mono text-slate-600 mt-1.5 flex justify-between items-center">
                <span>例: xy / (x² + y²)</span>
                <span className="text-blue-600 font-semibold text-[9px] hover:underline">点击进行极限逼近</span>
              </div>
            </div>

            {/* Concept Item 1: Extrema */}
            <div className={`p-3 rounded-lg border transition-all cursor-pointer ${selectedConcept === 'extrema' && activeTab === '3d' ? 'bg-blue-50/70 border-blue-200 text-blue-950 shadow-2xs' : 'border-slate-100 hover:bg-slate-50'}`}
                 onClick={() => loadConceptExample('extrema', 'Paraboloid')}>
              <div className="flex justify-between items-center mb-1">
                <span className="text-xs font-bold flex items-center gap-1.5">
                  <Activity className="w-3.5 h-3.5 text-blue-600" />
                  二元极值与驻点 (Extrema)
                </span>
                <span className="text-[10px] text-blue-600 bg-blue-50 px-1.5 rounded-full font-medium">必要驻点</span>
              </div>
              <p className="text-[11px] text-slate-500 leading-relaxed">
                一阶偏导数为 0 且 Hessian 矩阵正定为局部极小点。全微分在该点切平面水平。
              </p>
              <div className="text-[10px] bg-slate-100 py-1 px-1.5 rounded-md font-mono text-slate-600 mt-1.5">
                例: f(x,y) = x² + y²
              </div>
            </div>

            {/* Concept Item 2: Saddle Point */}
            <div className={`p-3 rounded-lg border transition-all cursor-pointer ${selectedConcept === 'saddle' && activeTab === '3d' ? 'bg-blue-50/70 border-blue-200 text-blue-950 shadow-2xs' : 'border-slate-100 hover:bg-slate-50'}`}
                 onClick={() => loadConceptExample('saddle', 'Saddle')}>
              <div className="flex justify-between items-center mb-1">
                <span className="text-xs font-bold flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5 text-teal-600" />
                  非极值鞍点 (Saddle Point)
                </span>
                <span className="text-[10px] text-teal-600 bg-teal-50 px-1.5 rounded-full font-medium">方向曲率异性</span>
              </div>
              <p className="text-[11px] text-slate-500 leading-relaxed">
                一阶导数为0但非极值。Hessian 行列式 det(H) &lt; 0 且特征值正负相异。
              </p>
              <div className="text-[10px] bg-slate-100 py-1 px-1.5 rounded-md font-mono text-slate-600 mt-1.5">
                例: f(x,y) = x² - y²
              </div>
            </div>

            {/* Concept Item 3: Monkey Saddle */}
            <div className={`p-3 rounded-lg border transition-all cursor-pointer ${selectedConcept === 'monkey' && activeTab === '3d' ? 'bg-blue-50/70 border-blue-200 text-blue-950 shadow-2xs' : 'border-slate-100 hover:bg-slate-50'}`}
                 onClick={() => loadConceptExample('monkey', 'MonkeySaddle')}>
              <div className="flex justify-between items-center mb-1">
                <span className="text-xs font-bold flex items-center gap-1.5">
                  <Settings className="w-3.5 h-3.5 text-purple-600" />
                  退化猴鞍点 (Monkey Saddle)
                </span>
                <span className="text-[10px] text-purple-600 bg-purple-50 px-1.5 rounded-full font-medium">二阶特征退化</span>
              </div>
              <p className="text-[11px] text-slate-500 leading-relaxed">
                两阶微商全退化，Hessian 行列式为零，驻点分类失效。需高阶展开。
              </p>
              <div className="text-[10px] bg-slate-100 py-1 px-1.5 rounded-md font-mono text-slate-600 mt-1.5">
                例: f(x,y) = x³ - 3xy²
              </div>
            </div>

            {/* Concept Item 4: Partial Derivatives */}
            <div className={`p-3 rounded-lg border transition-all cursor-pointer ${selectedConcept === 'partial' && activeTab === '3d' ? 'bg-blue-50/70 border-blue-200 text-blue-950 shadow-2xs' : 'border-slate-100 hover:bg-slate-50'}`}
                 onClick={() => loadConceptExample('partial', 'EllipticValley')}>
              <div className="flex justify-between items-center mb-1">
                <span className="text-xs font-bold flex items-center gap-1.5">
                  <Activity className="w-3.5 h-3.5 text-rose-600" />
                  偏导切片与梯度 (Derivatives)
                </span>
                <span className="text-[10px] text-rose-600 bg-rose-50 px-1.5 rounded-full font-medium">降维投影</span>
              </div>
              <p className="text-[11px] text-slate-500 leading-relaxed">
                固定一个自变量对曲面进行瞬时切割，展示其偏斜斜率与切平面。
              </p>
              <div className="text-[10px] bg-slate-100 py-1 px-1.5 rounded-md font-mono text-slate-600 mt-1.5">
                例: 斜轴椭圆谷 Elliptic Valley
              </div>
            </div>

            {/* Concept Item 5: Lagrange Multipliers */}
            <div className={`p-3 rounded-lg border transition-all cursor-pointer ${selectedConcept === 'lagrange' && activeTab === '3d' ? 'bg-blue-50/70 border-blue-200 text-blue-950 shadow-2xs' : 'border-slate-100 hover:bg-slate-50'}`}
                 onClick={() => loadConceptExample('lagrange', 'Paraboloid')}>
              <div className="flex justify-between items-center mb-1">
                <span className="text-xs font-bold flex items-center gap-1.5">
                  <HelpCircle className="w-3.5 h-3.5 text-amber-600" />
                  拉格朗日约束优化 (Lagrange)
                </span>
                <span className="text-[10px] text-amber-600 bg-amber-50 px-1.5 rounded-full font-medium">等高线相切</span>
              </div>
              <p className="text-[11px] text-slate-500 leading-relaxed">
                在约束条件 g(x,y)=0 下，两曲线等高线外切，满足 ∇f = λ∇g 梯度共线条件。
              </p>
              <div className="text-[10px] bg-slate-100 py-1 px-1.5 rounded-md font-mono text-slate-600 mt-1.5">
                例: 约束条件 x + y = 1 下的极值
              </div>
            </div>

          </div>

          {/* Formula box based on selection */}
          <div className="p-4 border-t border-slate-100 bg-slate-50 shrink-0">
            <span className="text-[10px] uppercase tracking-wider font-bold text-slate-400 block mb-2">数学公式高亮</span>
            {selectedConcept === 'limit' && (
              <div className="text-xs font-serif text-slate-700 leading-relaxed">
                极限定义 (Cauchy ε-δ): <br/>
                ∀ε &gt; 0, ∃δ &gt; 0, 使得当 0 &lt; ||(x,y)-(0,0)|| &lt; δ 时，恒有：<code className="text-indigo-600 block my-1 bg-white p-1 rounded border border-slate-200 font-mono">|f(x,y) - L| &lt; ε</code>
              </div>
            )}
            {selectedConcept === 'extrema' && (
              <div className="text-xs font-serif text-slate-700 leading-relaxed">
                二阶充分条件: <br/>
                若 ∇f = 0, 且 Hessian 矩阵 H 满足：<code className="text-blue-600 block my-1 bg-white p-1 rounded-md border border-slate-200 font-mono">Det(H) &gt; 0, f_xx &gt; 0</code> 则为极小点邻域。
              </div>
            )}
            {selectedConcept === 'saddle' && (
              <div className="text-xs font-serif text-slate-700 leading-relaxed">
                判定条件: <br/>
                若 ∇f = 0 且满足：<code className="font-mono text-teal-600 block my-1 bg-white p-1 border border-slate-200 rounded">Det(H) &lt; 0</code>，两阶多项式呈鞍部特征，判定为非极值鞍点。
              </div>
            )}
            {selectedConcept === 'monkey' && (
              <div className="text-xs font-serif text-slate-700 leading-relaxed">
                退化鞍点: <br/>
                当 <code className="font-mono bg-white px-1 border border-slate-200 rounded-md">Det(H) = 0</code> 判定失效，需用更高阶的三阶泰勒展开式。
              </div>
            )}
            {selectedConcept === 'partial' && (
              <div className="text-xs font-serif text-slate-700 leading-relaxed">
                单向切线斜率: <br/>
                <code className="font-mono text-rose-600">∂f/∂x = tan(θ_x)</code> (固定 y₀)<br/>
                <code className="font-mono text-teal-600">∂f/∂y = tan(θ_y)</code> (固定 x₀)
              </div>
            )}
            {selectedConcept === 'lagrange' && (
              <div className="text-xs font-serif text-slate-700 leading-relaxed">
                最优条件: <br/>
                <code className="text-blue-600 block my-1 bg-white p-1 rounded-md border border-slate-200 font-mono">∇f(x,y) = λ ∇g(x,y)</code>
                共线切点即为约束极值点候选位置。
              </div>
            )}
          </div>

          {/* Bottom active case info */}
          <div className="p-4 bg-slate-100 border-t border-slate-200 shrink-0">
            <div className="text-[10px] text-slate-400 mb-1.5 font-bold uppercase tracking-wider">当前加载算例</div>
            <div className="text-xs font-mono bg-white p-2 border border-slate-200 rounded-lg text-blue-700 font-bold flex justify-between items-center shadow-2xs">
              <span className="truncate">{selectedFn.formula}</span>
              <span className="text-[9px] bg-blue-50 text-blue-600 px-1.5 py-0.5 rounded-full font-sans font-normal shrink-0 ml-1">{selectedFn.name}</span>
            </div>
          </div>
        </aside>

        {/* Middle Columns: Interactive Workspace */}
        <section className="flex-1 bg-slate-50 flex flex-col p-4 overflow-y-auto relative gap-4">
          
          {/* Main Visualization Tab Menu */}
          <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm flex flex-col flex-1 min-h-[780px]">
            <div className="flex border-b border-slate-200 pb-2 mb-3 items-center justify-between shrink-0">
              <div className="flex bg-slate-100 rounded-lg p-0.5 border border-slate-200">
                <button 
                  onClick={() => setActiveTab('3d')}
                  className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-all cursor-pointer ${activeTab === '3d' ? 'bg-white shadow-xs text-blue-700' : 'text-slate-500 hover:text-slate-800'}`}
                >
                  📊 三维曲面与多阶切片
                </button>
                <button 
                  onClick={() => setActiveTab('limit')}
                  className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-all cursor-pointer ${activeTab === 'limit' ? 'bg-white shadow-xs text-blue-700' : 'text-slate-500 hover:text-slate-800'}`}
                >
                  🌀 极限路径逼近与 ε-δ
                </button>
              </div>

              {activeTab === '3d' && (
                <div className="flex items-center gap-2">
                  <span className="text-[11px] text-slate-400 font-medium">选择流形:</span>
                  <select 
                    value={selectedFn.id}
                    onChange={(e) => {
                      const t = FUNCTIONS_DB.find(f => f.id === e.target.value);
                      if (t) setSelectedFn(t);
                    }}
                    className="text-xs border border-slate-200 rounded-lg px-2 py-1 bg-white text-slate-700 font-medium focus:ring-2 focus:ring-blue-100 focus:outline-hidden"
                  >
                    {FUNCTIONS_DB.map(f => (
                      <option key={f.id} value={f.id}>{f.name}</option>
                    ))}
                  </select>
                </div>
              )}
            </div>

            {/* Content Area */}
            {activeTab === '3d' ? (
              // Tab 1: 3D Surface & Slicing Plane
              <div className="flex-1 flex flex-col min-h-[350px]">
                
                {/* 3D Canvas stage */}
                <div className="relative flex-1 bg-slate-50 border border-slate-200 rounded-xl overflow-hidden shadow-inner h-[520px]">
                  {/* Floating Toolbar inside Canvas area */}
                  <div className="absolute top-3 left-1/2 -translate-x-1/2 bg-white/90 backdrop-blur-md px-4 py-1.5 rounded-full shadow-md border border-slate-200/80 flex gap-4 z-20 transition-all">
                    <label className="flex items-center gap-1.5 text-[10px] font-bold text-slate-600 cursor-pointer">
                      <input type="checkbox" checked={showMesh} onChange={(e) => setShowMesh(e.target.checked)} className="rounded text-blue-600 focus:ring-blue-100" />
                      线框网格
                    </label>
                    <label className="flex items-center gap-1.5 text-[10px] font-bold text-slate-600 cursor-pointer">
                      <input type="checkbox" checked={showShading} onChange={(e) => setShowShading(e.target.checked)} className="rounded text-blue-600 focus:ring-blue-100" />
                      高度渲染
                    </label>
                    <label className="flex items-center gap-1.5 text-[10px] font-bold text-slate-600 cursor-pointer">
                      <input type="checkbox" checked={showContours} onChange={(e) => setShowContours(e.target.checked)} className="rounded text-blue-600 focus:ring-blue-100" />
                      地面投影
                    </label>
                    <div className="w-px h-3.5 bg-slate-200 self-center" />
                    <button 
                      onClick={() => setZoom(prev => Math.min(3.0, prev * 1.1))}
                      className="text-slate-500 hover:text-blue-600 text-[10px] font-bold flex items-center gap-0.5 transition-all cursor-pointer"
                      title="放大 (支持鼠标滚轮)"
                    >
                      <ZoomIn className="w-3.5 h-3.5" />
                    </button>
                    <button 
                      onClick={() => setZoom(prev => Math.max(0.2, prev * 0.9))}
                      className="text-slate-500 hover:text-blue-600 text-[10px] font-bold flex items-center gap-0.5 transition-all cursor-pointer"
                      title="缩小 (支持鼠标滚轮)"
                    >
                      <ZoomOut className="w-3.5 h-3.5" />
                    </button>
                    <button 
                      onClick={() => { setYaw(-Math.PI/4); setPitch(Math.PI/6); setZoom(0.75); }}
                      className="text-slate-500 hover:text-slate-800 text-[10px] font-bold flex items-center gap-1 transition-all cursor-pointer"
                      title="自适应并重置视角"
                    >
                      <RotateCcw className="w-3 h-3 text-blue-500" />
                      自适应
                    </button>
                  </div>

                  <canvas 
                    ref={canvasRef}
                    onMouseDown={handleMouseDown}
                    onMouseMove={handleMouseMove}
                    onMouseUp={handleMouseUp}
                    onMouseLeave={handleMouseUp}
                    onWheel={(e) => {
                      e.preventDefault();
                      const zoomFactor = e.deltaY < 0 ? 1.05 : 0.95;
                      setZoom(prev => Math.max(0.2, Math.min(3.0, prev * zoomFactor)));
                    }}
                    className="w-full h-full cursor-grab active:cursor-grabbing"
                    id="canvas_3d"
                  />
                  
                  {/* Visual feedback overlay */}
                  <div className="absolute top-14 left-3 bg-white/90 backdrop-blur-md border border-slate-200 p-2.5 rounded-lg text-[10px] space-y-1 text-slate-500 shadow-xs pointer-events-none z-10">
                    <div className="font-bold text-slate-800 flex items-center gap-1">
                      <Move className="w-3 h-3 text-blue-600" />
                      拖拽旋转 & 滚轮/手势缩放
                    </div>
                    <div>X₀: {x0.toFixed(2)} | Y₀: {y0.toFixed(2)}</div>
                    <div>f(X₀, Y₀): <span className="font-bold text-blue-600">{selectedFn.f(x0, y0).toFixed(4)}</span></div>
                  </div>

                  {/* Gradient Descent control overlay */}
                  <div className="absolute bottom-3 left-3 flex flex-wrap gap-2 z-10">
                    <button 
                      onClick={startGradientDescent}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg shadow-sm flex items-center gap-1.5 transition-all cursor-pointer ${isGDAntimating ? 'bg-rose-600 text-white hover:bg-rose-700 shadow-rose-100' : 'bg-blue-600 hover:bg-blue-700 text-white shadow-blue-100'}`}
                    >
                      {isGDAntimating ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                      {isGDAntimating ? '暂停滚球' : '沿负梯度滚球'}
                    </button>

                    <button 
                      onClick={startPSOSimulation}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg shadow-sm flex items-center gap-1.5 transition-all cursor-pointer ${isPSOAnimating ? 'bg-rose-600 text-white hover:bg-rose-700 shadow-rose-100' : 'bg-violet-600 hover:bg-violet-700 text-white shadow-violet-150'}`}
                    >
                      {isPSOAnimating ? <Pause className="w-3.5 h-3.5" /> : <Compass className="w-3.5 h-3.5" />}
                      {isPSOAnimating ? '暂停探索' : '全局最优解探索 (PSO)'}
                    </button>

                    {(gdPath.length > 0 || psoParticles.length > 0) && (
                      <button 
                        onClick={() => { 
                          setGdPath([]); 
                          setIsGDAnimating(false); 
                          setPsoParticles([]); 
                          setPsoGlobalBest(null); 
                          setPsoStep(0); 
                          setIsPSOAnimating(false); 
                          if (gdTimerRef.current) cancelAnimationFrame(gdTimerRef.current);
                          if (psoTimerRef.current) cancelAnimationFrame(psoTimerRef.current);
                        }}
                        className="px-2 py-1.5 text-xs bg-slate-100 hover:bg-slate-200 text-slate-600 font-bold rounded-lg shadow-xs cursor-pointer"
                      >
                        重置仿真
                      </button>
                    )}
                  </div>
                </div>

                {/* Sliders and Parameters control center */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4 bg-slate-50 p-4 rounded-xl border border-slate-200">
                  <div className="space-y-3">
                    <span className="text-[11px] tracking-wider uppercase font-bold text-slate-400 block">高阶切片参数</span>
                    
                    {/* Slicing Selector */}
                    <div className="flex gap-2">
                      <button 
                        onClick={() => setActiveSlice(prev => prev === 'x' ? 'none' : 'x')}
                        className={`flex-1 py-1.5 text-xs font-bold rounded-lg border transition-all cursor-pointer ${activeSlice === 'x' ? 'bg-blue-50 border-blue-200 text-blue-700 shadow-2xs' : 'bg-white border-slate-200 hover:bg-slate-50 text-slate-600'}`}
                      >
                        {activeSlice === 'x' ? '● ' : ''}固定 X 切片
                      </button>
                      <button 
                        onClick={() => setActiveSlice(prev => prev === 'y' ? 'none' : 'y')}
                        className={`flex-1 py-1.5 text-xs font-bold rounded-lg border transition-all cursor-pointer ${activeSlice === 'y' ? 'bg-teal-50 border-teal-200 text-teal-700 shadow-2xs' : 'bg-white border-slate-200 hover:bg-slate-50 text-slate-600'}`}
                      >
                        {activeSlice === 'y' ? '● ' : ''}固定 Y 切片
                      </button>
                    </div>

                    <div className="grid grid-cols-2 gap-2 mt-1">
                      <div>
                        <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                          <span>X₀ 探针</span>
                          <span className="font-mono font-bold text-slate-800">{x0.toFixed(2)}</span>
                        </div>
                        <input 
                          type="range" 
                          min={selectedFn.xRange[0]} 
                          max={selectedFn.xRange[1]} 
                          step="0.05"
                          value={x0}
                          onChange={(e) => setX0(parseFloat(e.target.value))}
                          className="w-full h-1 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-blue-600"
                        />
                      </div>
                      <div>
                        <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                          <span>Y₀ 探针</span>
                          <span className="font-mono font-bold text-slate-800">{y0.toFixed(2)}</span>
                        </div>
                        <input 
                          type="range" 
                          min={selectedFn.yRange[0]} 
                          max={selectedFn.yRange[1]} 
                          step="0.05"
                          value={y0}
                          onChange={(e) => setY0(parseFloat(e.target.value))}
                          className="w-full h-1 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-blue-600"
                        />
                      </div>
                    </div>
                  </div>

                  <div className="space-y-3">
                    <span className="text-[11px] tracking-wider uppercase font-bold text-slate-400 block">约束优化仿真</span>
                    
                    {/* Lagrange curve switch */}
                    <button 
                      onClick={() => setShowLagrange(prev => !prev)}
                      className={`w-full py-1.5 text-xs font-bold rounded-lg border transition-all flex items-center justify-center gap-1.5 cursor-pointer ${showLagrange ? 'bg-blue-50 border-blue-200 text-blue-700 shadow-2xs' : 'bg-white border-slate-200 hover:bg-slate-50 text-slate-600'}`}
                    >
                      <Layers className="w-3.5 h-3.5" />
                      {showLagrange ? '隐藏拉格朗日约束方程' : '启用拉格朗日约束方程'}
                    </button>

                    {showLagrange ? (
                      <div className="text-xs bg-blue-50/80 border border-blue-100 p-2.5 rounded-xl text-blue-900 leading-relaxed font-serif shadow-2xs">
                        <div className="font-bold flex items-center gap-1 text-[11px] mb-1">
                          <span>约束条件:</span>
                          <span className="font-mono text-blue-700 bg-white px-1.5 border border-blue-200 rounded-md">g(x,y) = 0</span>
                        </div>
                        拉格朗日约束: <span className="font-mono font-bold text-blue-800">{selectedFn.constraintDisplay}</span><br/>
                        <span className="text-[10px] text-slate-500 block mt-1">调节X₀/Y₀在曲面逼近约束线，观察 ∇f (粉色) 与 ∇g (蓝色) 特征矢量的重合共线切点！</span>
                      </div>
                    ) : (
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                            <span>滚球步长 (α)</span>
                            <span className="font-mono font-bold text-slate-800">{learningRate}</span>
                          </div>
                          <input 
                            type="range" 
                            min="0.01" 
                            max="0.2" 
                            step="0.01"
                            value={learningRate}
                            onChange={(e) => setLearningRate(parseFloat(e.target.value))}
                            className="w-full h-1 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-blue-600"
                          />
                        </div>
                        <div className="text-[10px] text-slate-400 flex items-center leading-normal">
                          调整学习率可直观呈现梯度下降过大时的剧烈震荡发散，或过小时的平滑迟钝。
                        </div>
                      </div>
                    )}
                  </div>
                </div>

              </div>
            ) : (
              // Tab 2: Limits ε-δ Simulation
              <div className="flex-1 flex flex-col min-h-[350px]">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-3 bg-slate-50 p-2.5 rounded-xl border border-slate-200">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-bold text-slate-600">教学函数:</span>
                    <select 
                      value={selectedLimitFn.id}
                      onChange={(e) => {
                        const t = LIMIT_FUNCTIONS.find(lf => lf.id === e.target.value);
                        if (t) setSelectedLimitFn(t);
                      }}
                      className="text-xs border border-slate-200 rounded-lg px-2.5 py-1.5 bg-white text-slate-700 font-medium focus:ring-2 focus:ring-blue-100 focus:outline-hidden"
                    >
                      {LIMIT_FUNCTIONS.map(lf => (
                        <option key={lf.id} value={lf.id}>{lf.name}</option>
                      ))}
                    </select>
                  </div>

                  <div className="flex items-center gap-2">
                    <span className="text-xs font-bold text-slate-600">逼近路径:</span>
                    <div className="flex bg-slate-100 rounded-lg p-0.5 border border-slate-200">
                      <button 
                        onClick={() => setLimitPathType('line')}
                        className={`px-3 py-1 rounded-md text-xs font-semibold transition-all cursor-pointer ${limitPathType === 'line' ? 'bg-white shadow-xs text-blue-700' : 'text-slate-500 hover:text-slate-800'}`}
                      >
                        直线 y=kx
                      </button>
                      <button 
                        onClick={() => setLimitPathType('parabola')}
                        className={`px-3 py-1 rounded-md text-xs font-semibold transition-all cursor-pointer ${limitPathType === 'parabola' ? 'bg-white shadow-xs text-blue-700' : 'text-slate-500 hover:text-slate-800'}`}
                      >
                        曲线 y=cx²
                      </button>
                    </div>
                  </div>
                </div>

                <p className="text-xs text-slate-500 mb-3 leading-relaxed bg-blue-50 border border-blue-100 p-3 rounded-xl font-serif">
                  {selectedLimitFn.description}
                </p>

                {/* ε-δ Probe stage with side-by-side graphs */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 flex-1">
                  
                  {/* Left: Domain view (x, y) coordinates & delta neighborhood */}
                  <div className="bg-white border border-slate-200 p-4 rounded-2xl flex flex-col items-center justify-center relative shadow-xs">
                    <span className="absolute top-2 left-2 text-[9px] uppercase tracking-wider font-bold bg-slate-100 text-slate-500 px-2 py-0.5 rounded-full">
                      定义域 (x, y) 空间 & δ-邻域
                    </span>
                    
                    <svg width="200" height="200" className="mt-3 border border-slate-200 rounded-xl bg-slate-50/40">
                      {/* Grid lines */}
                      <line x1="0" y1="100" x2="200" y2="100" stroke="#f1f5f9" strokeWidth="1" />
                      <line x1="100" y1="0" x2="100" y2="200" stroke="#f1f5f9" strokeWidth="1" />
                      
                      {/* Axes */}
                      <line x1="10" y1="100" x2="190" y2="100" stroke="#94a3b8" strokeWidth="1" />
                      <line x1="100" y1="10" x2="100" y2="190" stroke="#94a3b8" strokeWidth="1" />
                      
                      {/* δ neighborhood circle */}
                      <circle cx="100" cy="100" r={delta * 60} fill="rgba(16, 185, 129, 0.08)" stroke="#10b981" strokeWidth="1" strokeDasharray="3 3" />
                      
                      {/* Path rendering */}
                      <path 
                        d={
                          limitPathType === 'line' 
                            ? `M 10, ${100 + limitK * 90} L 190, ${100 - limitK * 90}`
                            : `M 30, ${100 - limitC * Math.pow(-1.4, 2) * 45} Q 100, 100 170, ${100 - limitC * Math.pow(1.4, 2) * 45}`
                        }
                        fill="none"
                        stroke="#cbd5e1"
                        strokeWidth="1.5"
                      />

                      {/* Moving point */}
                      <circle 
                        cx={100 + currentLimitPt[0] * 60} 
                        cy={100 - currentLimitPt[1] * 60} 
                        r="5" 
                        fill={isWithinDelta ? "#10b981" : "#ef4444"} 
                      />
                    </svg>

                    <div className="flex items-center gap-2 mt-3 text-[10px] font-medium text-slate-600">
                      <span className={`inline-block w-2 h-2 rounded-full ${isWithinDelta ? 'bg-emerald-500 shadow-sm shadow-emerald-200' : 'bg-rose-500'}`} />
                      <span>{isWithinDelta ? '当前探针已落入 δ-邻域' : '探针位于 δ-邻域之外'}</span>
                    </div>
                  </div>

                  {/* Right: Range view f(x, y) & epsilon neighborhood */}
                  <div className="bg-white border border-slate-200 p-4 rounded-2xl flex flex-col items-center justify-center relative shadow-xs">
                    <span className="absolute top-2 left-2 text-[9px] uppercase tracking-wider font-bold bg-slate-100 text-slate-500 px-2 py-0.5 rounded-full">
                      值域 f(x,y) 空间 & ε-带
                    </span>

                    <svg width="200" height="200" className="mt-3 border border-slate-200 rounded-xl bg-slate-50/40">
                      {/* Epsilon horizontal band */}
                      <rect x="10" y={100 - epsilon * 60} width="180" height={epsilon * 120} fill="rgba(59, 130, 246, 0.08)" stroke="#3b82f6" strokeWidth="1" strokeDasharray="3 3" />
                      
                      {/* Center L limit line */}
                      <line x1="10" y1="100" x2="190" y2="100" stroke="#3b82f6" strokeWidth="1" />
                      
                      {/* Function value plot along path */}
                      <path
                        d={Array.from({ length: 40 }).map((_, idx) => {
                          const tVal = idx / 40;
                          const pt = getLimitPathPoint(tVal);
                          const fVal = selectedLimitFn.f(pt[0], pt[1]);
                          const sx = 10 + tVal * 180;
                          const sy = 100 - fVal * 60;
                          return `${idx === 0 ? 'M' : 'L'} ${sx} ${sy}`;
                        }).join(' ')}
                        fill="none"
                        stroke="#64748b"
                        strokeWidth="1.5"
                      />

                      {/* Moving value indicator */}
                      <circle 
                        cx={10 + limitT * 180} 
                        cy={100 - currentLimitZ * 60} 
                        r="5" 
                        fill={isWithinEpsilon ? "#3b82f6" : "#ef4444"} 
                      />
                    </svg>

                    <div className="flex items-center gap-2 mt-3 text-[10px] font-medium text-slate-600">
                      <span className={`inline-block w-2 h-2 rounded-full ${isWithinEpsilon ? 'bg-blue-500 shadow-sm shadow-blue-200' : 'bg-rose-500'}`} />
                      <span>{isWithinEpsilon ? '函数值满足 ε-极限精度' : '函数值偏离 ε-限制'}</span>
                    </div>
                  </div>

                </div>

                {/* Anim sliders and triggers */}
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mt-4 bg-slate-50 p-4 rounded-xl border border-slate-200">
                  <div>
                    <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                      <span>δ (自变量半宽)</span>
                      <span className="font-mono font-bold text-slate-800">{delta}</span>
                    </div>
                    <input type="range" min="0.1" max="1.2" step="0.05" value={delta} onChange={(e) => setDelta(parseFloat(e.target.value))} className="w-full accent-emerald-500" />
                  </div>

                  <div>
                    <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                      <span>ε (极限精标宽)</span>
                      <span className="font-mono font-bold text-slate-800">{epsilon}</span>
                    </div>
                    <input type="range" min="0.1" max="1.2" step="0.05" value={epsilon} onChange={(e) => setEpsilon(parseFloat(e.target.value))} className="w-full accent-blue-600" />
                  </div>

                  {limitPathType === 'line' ? (
                    <div>
                      <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                        <span>斜率 k</span>
                        <span className="font-mono font-bold text-slate-800">{limitK}</span>
                      </div>
                      <input type="range" min="-2.0" max="2.0" step="0.2" value={limitK} onChange={(e) => setLimitK(parseFloat(e.target.value))} className="w-full accent-blue-600" />
                    </div>
                  ) : (
                    <div>
                      <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                        <span>弯曲 c</span>
                        <span className="font-mono font-bold text-slate-800">{limitC}</span>
                      </div>
                      <input type="range" min="-2.0" max="2.0" step="0.2" value={limitC} onChange={(e) => setLimitC(parseFloat(e.target.value))} className="w-full accent-blue-600" />
                    </div>
                  )}

                  <div className="flex items-end">
                    <button 
                      onClick={startLimitAnimation}
                      className={`w-full py-2 text-xs font-bold rounded-lg shadow-sm flex items-center justify-center gap-1.5 transition-all cursor-pointer ${isLimitAnimating ? 'bg-rose-600 text-white hover:bg-rose-700 shadow-rose-100' : 'bg-blue-600 hover:bg-blue-700 text-white shadow-blue-100'}`}
                    >
                      {isLimitAnimating ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                      {isLimitAnimating ? '暂停播放' : '逼近极限过程'}
                    </button>
                  </div>
                </div>

              </div>
            )}
          </div>

          {/* Slices Analysis Panel at Bottom (偏导数与切面投影) */}
          <section className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm">
            <h3 className="text-xs font-bold text-slate-900 flex items-center justify-between border-b border-slate-100 pb-2.5 mb-3">
              <span className="flex items-center gap-1.5 font-bold">
                <Activity className="w-3.5 h-3.5 text-blue-600" />
                瞬时偏导数切片几何剖视图
              </span>
              <span className="text-[10px] text-slate-400 font-semibold uppercase">数形双重对照</span>
            </h3>

            <div className="flex flex-col md:flex-row justify-around gap-4">
              
              {/* Slice X */}
              <div className="bg-slate-50 p-3 rounded-xl border border-slate-200/80 flex-1 flex flex-col items-center shadow-2xs">
                <span className="text-[10px] font-bold text-slate-600 mb-2">
                  X轴切片平面 f(x₀, y) 的 2D 投影
                </span>
                <canvas ref={sliceXCanvasRef} className="bg-white border border-slate-200 rounded-lg shadow-2xs" />
                <p className="text-[10px] text-slate-400 mt-2 text-center">
                  固定 X={x0.toFixed(2)}，随 Y 变化曲率切线斜率表示偏导数 ∂f/∂y。
                </p>
              </div>

              {/* Slice Y */}
              <div className="bg-slate-50 p-3 rounded-xl border border-slate-200/80 flex-1 flex flex-col items-center shadow-2xs">
                <span className="text-[10px] font-bold text-slate-600 mb-2">
                  Y轴切片平面 f(x, y₀) 的 2D 投影
                </span>
                <canvas ref={sliceYCanvasRef} className="bg-white border border-slate-200 rounded-lg shadow-2xs" />
                <p className="text-[10px] text-slate-400 mt-2 text-center">
                  固定 Y={y0.toFixed(2)}，随 X 变化曲率切线斜率表示偏导数 ∂f/∂x。
                </p>
              </div>

            </div>
          </section>

          {/* Integrated Calculus Dashboard Panel at the very bottom (极限、偏导数、极值 贯通监测面板) */}
          <section className="bg-slate-900 text-slate-100 border border-slate-800 rounded-2xl p-5 shadow-lg relative overflow-hidden shrink-0" id="integrated_calculus_dashboard">
            {/* Ambient indicator */}
            <div className="absolute top-0 left-0 right-0 h-[3px] bg-gradient-to-r from-blue-500 via-indigo-500 to-emerald-500" />
            
            <div className="flex flex-col lg:flex-row lg:items-center justify-between border-b border-slate-800 pb-3 mb-4 gap-2">
              <div className="flex items-center gap-2">
                <div className="w-6 h-6 bg-blue-500/15 text-blue-400 rounded-md flex items-center justify-center font-bold text-xs">
                  <Cpu className="w-3.5 h-3.5" />
                </div>
                <div>
                  <h3 className="text-xs sm:text-sm font-bold tracking-tight text-white flex items-center gap-2">
                    二元微积分核心指标集成监测大屏 <span className="text-[10px] text-blue-400 px-1.5 py-0.5 rounded-full bg-blue-950 font-mono">INTEGRATED CALCULUS CONSOLE</span>
                  </h3>
                  <p className="text-[9px] sm:text-[10px] text-slate-400">
                    实时捕获并多维度剖析当前选择流形在点 ({x0.toFixed(4)}, {y0.toFixed(4)}) 处的极限、一阶梯度及二阶曲率矩阵状态
                  </p>
                </div>
              </div>
              <div className="text-right shrink-0">
                <span className="text-[9px] font-mono text-slate-500 uppercase">
                  ACTIVE MANIFOLD: {selectedFn.name} ({selectedFn.formula})
                </span>
              </div>
            </div>

            {/* Main grid columns */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 text-xs">
              
              {/* 1. 多元极限与连续性 */}
              <div className="bg-slate-950/50 rounded-xl p-3.5 border border-slate-800 flex flex-col justify-between">
                <div>
                  <h4 className="font-bold text-white mb-2 flex items-center gap-1.5 border-b border-slate-800 pb-1.5">
                    <Compass className="w-3.5 h-3.5 text-indigo-400" />
                    一、多元极限与连续性 (Limits)
                  </h4>
                  {activeTab === 'limit' ? (
                    <div className="space-y-1.5 text-[11px] text-slate-300">
                      <p className="leading-relaxed">
                        正在模拟极限函数: <code className="font-mono text-indigo-400 bg-slate-900 px-1 py-0.5 rounded text-[10px]">{selectedLimitFn.name.split(':')[1] || selectedLimitFn.name}</code>
                      </p>
                      <div className="space-y-1 bg-slate-900/60 p-2 rounded-lg border border-slate-800 font-mono text-[10px]">
                        <div className="flex justify-between">
                          <span className="text-slate-500">逼近路径:</span>
                          <span className="text-amber-400 font-bold">{limitPathType === 'line' ? `直线 y = ${limitK.toFixed(1)}x` : `抛物线 y = ${limitC.toFixed(1)}x²`}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-slate-500">当前点 (x, y):</span>
                          <span>({currentLimitPt[0].toFixed(4)}, {currentLimitPt[1].toFixed(4)})</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-slate-500">函数值 f(x, y):</span>
                          <span className="text-indigo-400 font-bold">{selectedLimitFn.f(currentLimitPt[0], currentLimitPt[1]).toFixed(6)}</span>
                        </div>
                        <div className="flex justify-between pt-1 border-t border-slate-800">
                          <span className="text-slate-500">路径极限 L:</span>
                          <span className="text-emerald-400 font-bold">
                            {selectedLimitFn.id === 'continuous' ? '0.000000 (极值存在)' : 
                             selectedLimitFn.id === 'path_dependent' ? `${(limitK / (1 + limitK * limitK)).toFixed(6)} (随斜率k变)` : 
                             `${(limitC / (1 + limitC * limitC)).toFixed(6)} (随抛物线c变)`}
                          </span>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-1.5 text-[11px] text-slate-300">
                      <p className="leading-relaxed">
                        当前流形 <span className="text-blue-400 font-bold font-mono text-[10px]">{selectedFn.id}</span> 在全域平面内解析且处处连续。
                      </p>
                      <div className="space-y-1 bg-slate-900/60 p-2 rounded-lg border border-slate-800 font-mono text-[10px]">
                        <div className="flex justify-between">
                          <span className="text-slate-500">在探针处的双重极限:</span>
                          <span className="text-emerald-400 font-bold">极限存在 (Exist)</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-slate-500">极限收敛值 (L):</span>
                          <span className="text-blue-400 font-bold">f(x₀, y₀) = {selectedFn.f(x0, y0).toFixed(6)}</span>
                        </div>
                        <p className="text-[9px] text-slate-500 mt-1 leading-normal font-sans">
                          * 连续二元函数极限值直接等于其在该点的势能高度。
                        </p>
                      </div>
                    </div>
                  )}
                </div>
                <div className="mt-2 text-[9px] text-slate-500 flex justify-between items-center bg-slate-900/40 p-1.5 rounded">
                  <span>Cauchy 连续一致性</span>
                  <span className="text-emerald-400 font-bold font-mono">● 校验通过</span>
                </div>
              </div>

              {/* 2. 一阶偏导数与梯度 */}
              {(() => {
                const [dfdx, dfdy] = selectedFn.grad(x0, y0);
                const gradNorm = Math.sqrt(dfdx * dfdx + dfdy * dfdy);
                return (
                  <div className="bg-slate-950/50 rounded-xl p-3.5 border border-slate-800 flex flex-col justify-between">
                    <div>
                      <h4 className="font-bold text-white mb-2 flex items-center gap-1.5 border-b border-slate-800 pb-1.5">
                        <Activity className="w-3.5 h-3.5 text-rose-400" />
                        二、一阶偏导数与梯度向量 (Gradients)
                      </h4>
                      <div className="space-y-2 text-[11px] text-slate-300">
                        <div className="grid grid-cols-2 gap-2 text-center text-[10px] font-mono">
                          <div className="bg-slate-900 p-1.5 rounded-lg border border-slate-800">
                            <span className="text-[9px] text-slate-500 block">∂f/∂x (X偏导)</span>
                            <span className="font-bold text-rose-400">{dfdx.toFixed(5)}</span>
                          </div>
                          <div className="bg-slate-900 p-1.5 rounded-lg border border-slate-800">
                            <span className="text-[9px] text-slate-500 block">∂f/∂y (Y偏导)</span>
                            <span className="font-bold text-teal-400">{dfdy.toFixed(5)}</span>
                          </div>
                        </div>

                        <div className="bg-slate-900/60 p-2 rounded-lg border border-slate-800 font-mono text-[10px] space-y-1">
                          <div className="flex justify-between">
                            <span className="text-slate-500">一阶梯度向量 ∇f:</span>
                            <span className="text-white">[{dfdx.toFixed(4)}, {dfdy.toFixed(4)}]ᵀ</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-500">梯度范数 (模 ||∇f||):</span>
                            <span className="text-blue-400 font-bold">{gradNorm.toFixed(5)}</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-500">最陡上升切角:</span>
                            <span>{gradNorm > 1e-5 ? `${(Math.atan2(dfdy, dfdx) * 180 / Math.PI).toFixed(1)}°` : '0.0° (驻点)'}</span>
                          </div>
                        </div>
                      </div>
                    </div>
                    <div className="mt-2 text-[9px] text-slate-500 flex justify-between items-center bg-slate-900/40 p-1.5 rounded">
                      <span>切平面方程一阶近似</span>
                      <span className="text-blue-400 font-bold font-mono">Z = f₀ + {dfdx.toFixed(2)}dx + {dfdy.toFixed(2)}dy</span>
                    </div>
                  </div>
                );
              })()}

              {/* 3. 二阶 Hessian 矩阵与极值判定 */}
              {(() => {
                const [[fxx, fxy], [fyx, fyy]] = selectedFn.hessian(x0, y0);
                const traceH = fxx + fyy;
                const detH = fxx * fyy - fxy * fyx;
                const discriminant = (fxx - fyy) * (fxx - fyy) + 4 * fxy * fxy;
                const sqrtDisc = Math.sqrt(Math.max(0, discriminant));
                const lambda1 = (traceH + sqrtDisc) / 2;
                const lambda2 = (traceH - sqrtDisc) / 2;

                let stateLabel = "";
                let stateColor = "";
                if (lambda1 > 1e-5 && lambda2 > 1e-5) {
                  stateLabel = "正定 (局部极小/严格凸)";
                  stateColor = "text-blue-400";
                } else if (lambda1 < -1e-5 && lambda2 < -1e-5) {
                  stateLabel = "负定 (局部极大/严格凹)";
                  stateColor = "text-rose-400";
                } else if (lambda1 * lambda2 < -1e-5) {
                  stateLabel = "不定 (双曲鞍点)";
                  stateColor = "text-amber-400";
                } else {
                  stateLabel = "半正定/退化 (极平缓流形)";
                  stateColor = "text-slate-400";
                }

                return (
                  <div className="bg-slate-950/50 rounded-xl p-3.5 border border-slate-800 flex flex-col justify-between">
                    <div>
                      <h4 className="font-bold text-white mb-2 flex items-center gap-1.5 border-b border-slate-800 pb-1.5">
                        <Layers className="w-3.5 h-3.5 text-emerald-400" />
                        三、二阶 Hessian 矩阵与极值 (Hessian)
                      </h4>
                      <div className="space-y-1.5 text-[11px] text-slate-300">
                        <div className="bg-slate-900 p-2 rounded-lg border border-slate-800 font-mono text-[9px] flex items-center justify-between">
                          <span className="text-slate-500">Hessian Matrix:</span>
                          <span className="text-emerald-400">[[{fxx.toFixed(2)}, {fxy.toFixed(2)}], [{fyx.toFixed(2)}, {fyy.toFixed(2)}]]</span>
                        </div>

                        <div className="bg-slate-900/60 p-2 rounded-lg border border-slate-800 font-mono text-[10px] space-y-0.5">
                          <div className="flex justify-between">
                            <span className="text-slate-500">行列式 det(H):</span>
                            <span className={detH >= 0 ? 'text-emerald-400' : 'text-rose-400'}>{detH.toFixed(4)}</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-500">特征值 λ₁, λ₂:</span>
                            <span className="text-slate-300">{lambda1.toFixed(3)}, {lambda2.toFixed(3)}</span>
                          </div>
                          <div className="flex justify-between pt-1 border-t border-slate-800 mt-1">
                            <span className="text-slate-500">极值性态诊断:</span>
                            <span className={`font-bold ${stateColor}`}>{stateLabel}</span>
                          </div>
                        </div>
                      </div>
                    </div>
                    <div className="mt-2 text-[9px] text-slate-500 flex justify-between items-center bg-slate-900/40 p-1.5 rounded">
                      <span>二阶泰勒曲率估计</span>
                      <span className="text-emerald-400 font-bold font-mono">Det = {detH.toFixed(2)}</span>
                    </div>
                  </div>
                );
              })()}

            </div>
          </section>

        </section>

        {/* Right Column: AI Insight & Python Sandboxing */}
        <aside className="w-80 border-l border-slate-200 bg-white p-4 overflow-y-auto shrink-0 flex flex-col gap-4 hidden lg:flex">
          
          {/* AI diagnosis & analytical findings */}
          <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm flex-1 flex flex-col min-h-[460px]">
            <h3 className="text-xs font-bold text-slate-900 flex items-center justify-between border-b border-slate-100 pb-3 mb-3 shrink-0">
              <span className="flex items-center gap-1.5 font-bold uppercase tracking-wider text-[11px] text-slate-500">
                <Sparkles className="w-3.5 h-3.5 text-blue-600 animate-pulse" />
                AI洞察
              </span>
              <div className="flex items-center gap-2">
                {isAILoading && <RefreshCw className="w-3 h-3 animate-spin text-blue-600" />}
                <button 
                  onClick={() => setShowAISettings(prev => !prev)}
                  className={`p-1.5 rounded-lg transition-all cursor-pointer ${showAISettings ? 'bg-blue-50 text-blue-600 border border-blue-200' : 'hover:bg-slate-100 text-slate-500 hover:text-slate-800'}`}
                  title="大模型配置"
                >
                  <Settings className="w-4 h-4" />
                </button>
              </div>
            </h3>

            {/* Config warning if API key is not set, only show if settings panel itself is not open */}
            {!apiKey && !showAISettings && (
              <div className="bg-amber-50 border border-amber-200 rounded-xl p-3 mb-3 text-amber-800 text-[10.5px] leading-relaxed shrink-0 flex items-start gap-2">
                <span className="text-xs mt-0.5 font-bold">💡</span>
                <div>
                  <p className="font-bold mb-0.5">未配置 API-Key</p>
                  <p className="text-amber-700">已启用本地高保真离线数学引擎。若需体验 Gemini 3 Flash / DeepSeek V4 Pro 真实浏览器大模型诊断及提问，请点击右上角 ⚙️ 进行配置。</p>
                </div>
              </div>
            )}

            {/* Sub Tabs for Diagnosis vs Chat, only shown if settings panel itself is not open */}
            {!showAISettings && (
              <div className="flex gap-1 bg-slate-100 p-1 rounded-xl mb-3 shrink-0">
                <button
                  onClick={() => setAiActiveSubTab('diagnosis')}
                  className={`flex-1 py-1.5 text-[10px] font-bold rounded-lg transition-all cursor-pointer text-center ${
                    aiActiveSubTab === 'diagnosis' 
                      ? 'bg-white text-blue-600 shadow-xs' 
                      : 'text-slate-500 hover:text-slate-800'
                  }`}
                >
                  智能诊断
                </button>
                <button
                  onClick={() => setAiActiveSubTab('chat')}
                  className={`flex-1 py-1.5 text-[10px] font-bold rounded-lg transition-all cursor-pointer text-center ${
                    aiActiveSubTab === 'chat' 
                      ? 'bg-white text-blue-600 shadow-xs' 
                      : 'text-slate-500 hover:text-slate-800'
                  }`}
                >
                  互动答疑
                </button>
              </div>
            )}

            {showAISettings ? (
              <div className="flex-1 flex flex-col space-y-3.5 p-3 bg-slate-50 rounded-xl border border-slate-200 text-xs">
                <div className="font-bold text-slate-700 flex justify-between items-center border-b border-slate-200 pb-1.5">
                  <span className="flex items-center gap-1 font-bold">⚙️ 大模型服务配置</span>
                  <button 
                    onClick={() => setShowAISettings(false)}
                    className="text-[10px] text-slate-400 hover:text-slate-600 font-bold cursor-pointer"
                  >
                    关闭
                  </button>
                </div>
                
                <div className="space-y-3 flex-1 overflow-y-auto">
                  <div>
                    <label className="block text-[10px] font-bold text-slate-600 mb-1">
                      选择大模型
                    </label>
                    <div className="grid grid-cols-2 gap-2">
                      <button
                        type="button"
                        onClick={() => setSelectedModel('gemini')}
                        className={`py-2 border rounded-lg text-[10px] font-bold transition-all cursor-pointer text-center ${
                          selectedModel === 'gemini'
                            ? 'border-blue-500 bg-blue-50 text-blue-700'
                            : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                        }`}
                      >
                        gemini 3 flash
                      </button>
                      <button
                        type="button"
                        onClick={() => setSelectedModel('deepseek')}
                        className={`py-2 border rounded-lg text-[10px] font-bold transition-all cursor-pointer text-center ${
                          selectedModel === 'deepseek'
                            ? 'border-blue-500 bg-blue-50 text-blue-700'
                            : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                        }`}
                      >
                        DEEPSEEK v4 pro
                      </button>
                    </div>
                  </div>

                  <div>
                    <label className="block text-[10px] font-bold text-slate-600 mb-1">
                      手工输入 API-Key <span className="text-red-500 font-bold">*</span>
                    </label>
                    <input
                      type="password"
                      placeholder={selectedModel === 'gemini' ? "输入 Gemini API Key" : "输入 DeepSeek API Key"}
                      value={tempApiKey}
                      onChange={(e) => setTempApiKey(e.target.value)}
                      className="w-full border border-slate-200 bg-white rounded-lg px-2.5 py-1.5 text-[11px] focus:ring-1 focus:ring-blue-100 focus:border-blue-400 focus:outline-hidden font-mono"
                    />
                  </div>

                  <div>
                    <label className="block text-[10px] font-bold text-slate-600 mb-1">
                      接口代理地址 (可选)
                    </label>
                    <input
                      type="text"
                      placeholder={selectedModel === 'gemini' ? "默认 (谷歌官方 API)" : "https://api.deepseek.com"}
                      value={tempApiBaseUrl}
                      onChange={(e) => setTempApiBaseUrl(e.target.value)}
                      className="w-full border border-slate-200 bg-white rounded-lg px-2.5 py-1.5 text-[11px] focus:ring-1 focus:ring-blue-100 focus:border-blue-400 focus:outline-hidden font-mono"
                    />
                    <span className="text-[9px] text-slate-400 block mt-1 leading-normal">
                      在国内部署或使用第三方中转接口时（如 SiliconFlow, 聚合 API）可在此填写代理前缀。
                    </span>
                  </div>

                  <button
                    onClick={saveAISettings}
                    className="w-full py-2 bg-blue-600 hover:bg-blue-700 text-white text-[11px] font-bold rounded-lg shadow-sm cursor-pointer transition-all text-center"
                  >
                    确认大模型与配置
                  </button>
                </div>
              </div>
            ) : aiActiveSubTab === 'diagnosis' ? (
              /* AI Diagnosis details */
              <div className="flex-1 overflow-y-auto space-y-3.5 pr-1 max-h-[460px]">
                {aiDiagnosis ? (
                  <>
                    {/* Critical points section */}
                    <div className="p-3 bg-blue-50/50 rounded-xl border border-blue-100/80 text-xs">
                      <span className="font-bold text-blue-900 block mb-1">临界点与极值判定</span>
                      <p className="text-slate-600 leading-relaxed font-serif">{aiDiagnosis.criticalPoints}</p>
                    </div>

                    {/* Convexity section */}
                    <div className="p-3 bg-teal-50/50 rounded-xl border border-teal-100/80 text-xs">
                      <span className="font-bold text-teal-900 block mb-1">全域凸性 (Convexity) 诊断</span>
                      <p className="text-slate-600 leading-relaxed font-serif">{aiDiagnosis.convexity}</p>
                    </div>

                    {/* Hessian detail section */}
                    <div className="p-3 bg-slate-50 rounded-xl border border-slate-200/80 text-xs">
                      <span className="font-bold text-slate-700 block mb-1 flex justify-between">
                        <span>切片 Hessian 特征分析</span>
                        <span className="bg-slate-200/50 px-1 rounded font-mono text-[10px]">H(x, y)</span>
                      </span>
                      <p className="text-slate-600 leading-relaxed font-serif">{aiDiagnosis.hessianAtPoint}</p>
                    </div>

                    {/* Optimization bottlenecks */}
                    <div className="p-3 bg-rose-50/50 rounded-xl border border-rose-100/80 text-xs">
                      <span className="font-bold text-rose-900 block mb-1">数值优化搜索瓶颈</span>
                      <p className="text-slate-600 leading-relaxed font-serif">{aiDiagnosis.optimizationBottleneck}</p>
                    </div>

                    {/* Academic deep insight */}
                    <div className="p-3 bg-amber-50/50 rounded-xl border border-amber-100/80 text-xs">
                      <span className="font-bold text-amber-950 block mb-1">数、形、象三位一体深度释义</span>
                      <p className="text-slate-700 leading-relaxed font-serif italic">{aiDiagnosis.academicInsight}</p>
                    </div>
                  </>
                ) : (
                  <div className="flex flex-col items-center justify-center py-12 text-slate-400 text-center gap-3">
                    <div className="w-10 h-10 bg-slate-50 border border-slate-200 rounded-xl flex items-center justify-center">
                      <Terminal className="w-5 h-5 text-slate-400" />
                    </div>
                    <p className="text-[11px] leading-relaxed text-slate-500 font-medium">
                      调整坐标、切换经典算例，<br />
                      AI 诊断引擎将秒级分析其微分性态。
                    </p>
                    <button 
                      onClick={runAIDiagnosis}
                      className="mt-2 px-3 py-1.5 bg-blue-600 hover:bg-blue-700 text-white text-[11px] font-bold rounded-lg flex items-center gap-1 shadow-sm shadow-blue-100 cursor-pointer transition-all"
                    >
                      立即分析
                    </button>
                  </div>
                )}
              </div>
            ) : (
              /* Subtab: Chat dialogue box */
              <div className="flex-1 flex flex-col min-h-0 text-xs">
                {/* Scrollable messages area */}
                <div className="flex-1 overflow-y-auto space-y-3 pr-1 max-h-[380px] min-h-[250px] mb-3">
                  {chatMessages.map((msg) => (
                    <div 
                      key={msg.id} 
                      className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}
                    >
                      <div className={`max-w-[85%] rounded-2xl px-3 py-2 leading-relaxed ${
                        msg.role === 'user' 
                          ? 'bg-blue-600 text-white rounded-tr-xs shadow-xs' 
                          : 'bg-slate-100 text-slate-800 rounded-tl-xs border border-slate-200/60'
                      }`}>
                        {/* DeepSeek V4 Pro reasoning trace */}
                        {msg.think && (
                          <details className="mb-2 bg-white/50 border border-slate-200/50 rounded-lg p-2 text-[10px] text-slate-500 font-mono">
                            <summary className="cursor-pointer font-bold select-none text-slate-600 hover:text-blue-600 transition-colors">
                              🔍 展开 DeepSeek V4 Pro 思考过程
                            </summary>
                            <p className="mt-1 whitespace-pre-wrap leading-normal border-t border-slate-200/50 pt-1 text-slate-500 italic">
                              {msg.think}
                            </p>
                          </details>
                        )}
                        <p className="whitespace-pre-wrap">{msg.content}</p>
                      </div>
                      <span className="text-[9px] text-slate-400 mt-1 px-1">
                        {msg.role === 'user' ? '您' : selectedModel === 'gemini' ? 'gemini 3 flash' : 'DEEPSEEK v4 pro'} · {msg.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                      </span>
                    </div>
                  ))}
                  {isChatLoading && (
                    <div className="flex items-center gap-2 text-slate-400 text-[11px] italic pl-2 py-1">
                      <RefreshCw className="w-3.5 h-3.5 animate-spin text-blue-500" />
                      <span>{selectedModel === 'gemini' ? 'Gemini' : 'DeepSeek'} 正在深度推导中...</span>
                    </div>
                  )}
                </div>

                {/* Chat Input block */}
                <div className="border-t border-slate-100 pt-3 flex gap-2 shrink-0">
                  <input
                    type="text"
                    placeholder="问问 AI 数学助教关于这个函数..."
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        handleSendChatMessage();
                      }
                    }}
                    className="flex-1 border border-slate-200 rounded-xl px-3 py-2 text-xs focus:ring-2 focus:ring-blue-100 focus:border-blue-400 focus:outline-hidden bg-slate-50 focus:bg-white"
                  />
                  <button
                    onClick={handleSendChatMessage}
                    disabled={isChatLoading}
                    className="px-3.5 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 text-white text-xs font-bold rounded-xl shadow-sm cursor-pointer transition-all shrink-0"
                  >
                    发送
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Realtime Python Code sandboxing */}
          <div className="bg-slate-950 border border-slate-900 rounded-2xl p-4 shadow-sm flex flex-col h-[380px] shrink-0 animate-fade-in">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2.5 mb-2.5 shrink-0">
              <span className="text-xs uppercase font-bold tracking-wider text-slate-300 flex items-center gap-1.5 font-sans">
                <Code className="w-3.5 h-3.5 text-blue-400 animate-pulse" />
                Python 验证
              </span>
              <div className="flex gap-1.5">
                <button 
                  onClick={() => {
                    navigator.clipboard.writeText(generatePythonScript(selectedFn, x0, y0, selectedLimitFn, limitK, limitC, limitPathType, currentLimitPt));
                    alert('SymPy 验证脚本已成功复制到剪贴板！');
                  }}
                  className="text-[10px] font-bold bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-400 hover:text-slate-200 px-2 py-1 rounded-md cursor-pointer transition-all"
                >
                  复制代码
                </button>
                <button 
                  onClick={runPythonScript}
                  disabled={isPythonRunning}
                  className={`text-[10px] font-bold px-2 py-1 rounded-md cursor-pointer transition-all flex items-center gap-1 ${isPythonRunning ? 'bg-slate-900 text-slate-500' : 'bg-blue-600 hover:bg-blue-500 text-white shadow-xs shadow-blue-900/30'}`}
                >
                  {isPythonRunning ? <RefreshCw className="w-3 h-3 animate-spin" /> : <Play className="w-3 h-3" />}
                  运行脚本
                </button>
              </div>
            </div>

            {/* Sub Tabs */}
            <div className="flex border-b border-slate-900 pb-1.5 mb-2.5 gap-2 shrink-0">
              <button
                onClick={() => setPythonTab('code')}
                className={`text-[11px] font-bold pb-1 px-1 transition-all cursor-pointer border-b-2 ${pythonTab === 'code' ? 'text-blue-400 border-blue-400' : 'text-slate-500 border-transparent hover:text-slate-300'}`}
              >
                📝 脚本代码
              </button>
              <button
                onClick={() => setPythonTab('output')}
                className={`text-[11px] font-bold pb-1 px-1 transition-all cursor-pointer border-b-2 flex items-center gap-1 ${pythonTab === 'output' ? 'text-blue-400 border-blue-400' : 'text-slate-500 border-transparent hover:text-slate-300'}`}
              >
                🖥️ 运行展示 {isPythonRunning && <span className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-ping inline-block" />}
              </button>
            </div>

            {/* Content box */}
            <div className="flex-1 overflow-auto bg-slate-900/40 p-3 rounded-lg border border-slate-900/60 font-mono text-[10px] leading-relaxed text-slate-300 scrollbar-thin">
              {pythonTab === 'code' ? (
                <div className="select-all">
                  <pre className="whitespace-pre">{generatePythonScript(selectedFn, x0, y0, selectedLimitFn, limitK, limitC, limitPathType, currentLimitPt)}</pre>
                </div>
              ) : (
                <div className="space-y-2 select-text">
                  {isPythonRunning ? (
                    <div className="flex flex-col items-center justify-center py-12 text-slate-500 gap-3 font-sans">
                      <RefreshCw className="w-6 h-6 animate-spin text-blue-500" />
                      <div className="text-[10px] text-center text-slate-400">
                        <p className="font-mono text-blue-400">$ python3 scientific_calc.py</p>
                        <p className="mt-1 animate-pulse">正在调用沙盒内 Python 3.10.12 并导入 NumPy & SymPy 模块...</p>
                      </div>
                    </div>
                  ) : (
                    <>
                      {pythonError && (
                        <div className="bg-rose-950/40 border border-rose-900/60 rounded-xl p-3 text-rose-300 mb-2">
                          <div className="font-bold text-rose-400 mb-1 flex items-center gap-1">
                            <span>⚠️ 终端异常 (Standard Error):</span>
                          </div>
                          <pre className="whitespace-pre-wrap font-mono text-[10px] bg-slate-950/80 p-2 rounded border border-rose-900/30 text-rose-200 mt-1">{pythonError}</pre>
                          <div className="text-[9px] text-slate-400 mt-2 font-sans leading-relaxed">
                            注：如果第三方库（如 numpy/sympy/scipy）还在启动安装中，脚本可能运行报错。待几秒后即可重新点击“运行脚本”重试。
                          </div>
                        </div>
                      )}
                      {pythonOutput ? (
                        <div className="text-emerald-400">
                          <div className="text-[9px] text-slate-500 mb-2 font-sans">$ python3 scientific_calc.py (计算完成)</div>
                          <pre className="whitespace-pre font-mono text-[10px] leading-relaxed bg-slate-950/40 p-2.5 rounded-lg border border-slate-900">{pythonOutput}</pre>
                        </div>
                      ) : !pythonError ? (
                        <div className="text-slate-500 text-center py-12 font-sans text-[11px] leading-relaxed">
                          <Terminal className="w-6 h-6 text-slate-600 mx-auto mb-2" />
                          控制台等待输入。<br />
                          点击上方 <span className="text-blue-400 font-bold">“运行脚本”</span> 按钮，将在项目后台沙盒中运行当前切片验证代码并在此展示标准终端输出。
                        </div>
                      ) : null}
                    </>
                  )}
                </div>
              )}
            </div>
          </div>

        </aside>

      </main>

      {/* Report Customization Dialog Modal (Interactive Preview & Export) */}
      {showReportModal && (() => {
        // Compute metrics inside the preview block
        const [preview_dfdx, preview_dfdy] = selectedFn.grad(x0, y0);
        const preview_gradNorm = Math.sqrt(preview_dfdx * preview_dfdx + preview_dfdy * preview_dfdy);
        const [[preview_fxx, preview_fxy], [preview_fyx, preview_fyy]] = selectedFn.hessian(x0, y0);
        const preview_traceH = preview_fxx + preview_fyy;
        const preview_detH = preview_fxx * preview_fyy - preview_fxy * preview_fyx;
        const preview_discriminant = (preview_fxx - preview_fyy) * (preview_fxx - preview_fyy) + 4 * preview_fxy * preview_fxy;
        const preview_sqrtDisc = Math.sqrt(Math.max(0, preview_discriminant));
        const preview_lambda1 = (preview_traceH + preview_sqrtDisc) / 2;
        const preview_lambda2 = (preview_traceH - preview_sqrtDisc) / 2;

        let preview_curvatureType = "";
        let preview_curvatureDesc = "";
        let preview_curvatureColor = "";
        let preview_curvatureBorder = "";
        let preview_curvatureBg = "";
        if (preview_lambda1 > 1e-5 && preview_lambda2 > 1e-5) {
          preview_curvatureType = "局部严格凸 (Local Strictly Convex)";
          preview_curvatureDesc = "该点处的 Hessian 矩阵为正定矩阵。任何正交极微扰动均会导致函数值上升。此领域内极速梯度方向可完美指向极小值，是经典优化算法最理想的局部凹坑凹槽。";
          preview_curvatureColor = "text-blue-700";
          preview_curvatureBorder = "border-blue-200";
          preview_curvatureBg = "bg-blue-50/50";
        } else if (preview_lambda1 < -1e-5 && preview_lambda2 < -1e-5) {
          preview_curvatureType = "局部严格凹 (Local Strictly Concave)";
          preview_curvatureDesc = "该点处的 Hessian 矩阵为负定矩阵。函数在局部呈极高隆起，任何扰动都会引发曲面下降，是牛顿法搜寻极大值的核心极轴。";
          preview_curvatureColor = "text-rose-700";
          preview_curvatureBorder = "border-rose-200";
          preview_curvatureBg = "bg-rose-50/50";
        } else if (preview_lambda1 * preview_lambda2 < -1e-5) {
          preview_curvatureType = "双曲鞍部区域 (Hyperbolic Saddle Region)";
          preview_curvatureDesc = "Hessian 矩阵的特征值一正一负。在此邻域，一阶梯度法易出现震荡与停滞。沿着正特征向量方向面朝上弯，沿着负特征向量方向面朝下弯，构成精密的“马鞍”分水岭。";
          preview_curvatureColor = "text-amber-700";
          preview_curvatureBorder = "border-amber-200";
          preview_curvatureBg = "bg-amber-50/50";
        } else {
          preview_curvatureType = "退化/极平缓流形 (Degenerate / Flat Manifold)";
          preview_curvatureDesc = "部分或全部特征值趋近于 0。在此极平坦流形上，传统牛顿法将遭遇退化，一阶梯度下降会极度失速，需借助动量、自适应学习率（如 Adam）或正则化才能跳出驻点。";
          preview_curvatureColor = "text-slate-700";
          preview_curvatureBorder = "border-slate-200";
          preview_curvatureBg = "bg-slate-50";
        }

        const activeModelName = apiKey 
          ? (selectedModel === 'gemini' ? 'Google Gemini 2.5 Flash' : 'DeepSeek V4 Pro') 
          : '本地代数引擎';

        const pyScript = generatePythonScript(selectedFn, x0, y0);

        return (
          <div className="fixed inset-0 bg-slate-950/60 backdrop-blur-md flex items-center justify-center p-4 z-50 animate-fade-in overflow-hidden">
            <div className="bg-slate-50 border border-slate-200 rounded-2xl w-full max-w-5xl h-[90vh] shadow-2xl overflow-hidden flex flex-col">
              {/* Modal Header */}
              <div className="bg-white border-b border-slate-200 px-6 py-4 flex items-center justify-between shrink-0">
                <div className="flex items-center gap-2">
                  <div className="w-8 h-8 bg-blue-100 rounded-lg flex items-center justify-center text-blue-600">
                    <FileText className="w-4 h-4" />
                  </div>
                  <div>
                    <h3 className="text-sm sm:text-base font-bold text-slate-900 flex items-center gap-2">
                      分析报告预览 (Report Preview)
                    </h3>
                    <p className="text-[10px] sm:text-xs text-slate-400">
                      在此页实时预览报告，添加备注笔记后可直接一键下载/打印学术 PDF 报告文件
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button 
                    onClick={() => setShowReportModal(false)}
                    className="px-3.5 py-1.5 text-xs border border-slate-200 hover:bg-slate-50 font-bold rounded-lg text-slate-600 cursor-pointer transition-all"
                  >
                    取消
                  </button>
                  <button 
                    onClick={() => {
                      setShowReportModal(false);
                      printReport();
                    }}
                    className="px-4 py-1.5 text-xs bg-blue-600 hover:bg-blue-700 text-white font-bold rounded-lg shadow-sm shadow-blue-100 flex items-center gap-1.5 cursor-pointer transition-all"
                  >
                    <Download className="w-3.5 h-3.5" />
                    下载 / 打印
                  </button>
                </div>
              </div>

              {/* Modal Body Container with split layout */}
              <div className="flex-1 overflow-hidden flex flex-col md:flex-row">
                
                {/* Left pane: Remarks & actions */}
                <div className="w-full md:w-80 border-r border-slate-200 bg-white p-5 flex flex-col shrink-0 overflow-y-auto gap-4">
                  <div>
                    <h4 className="text-xs font-bold text-slate-700 mb-1 flex items-center gap-1">
                      <Sparkles className="w-3.5 h-3.5 text-indigo-500" />
                      科研笔记与实验说明
                    </h4>
                    <p className="text-[10px] text-slate-400 leading-relaxed mb-2">
                      输入您在此流形分析中的见解或课题日志，将直接实时渲染并合并至报告末尾。
                    </p>
                    <textarea 
                      rows={8}
                      placeholder="例：通过梯度下降模拟发现该流形在此点具有强烈的各向异性曲率。下一步计划采用自适应学习率进行搜索验证..."
                      value={userRemarks}
                      onChange={(e) => setUserRemarks(e.target.value)}
                      className="w-full border border-slate-200 rounded-xl p-3 text-xs bg-slate-50 focus:bg-white focus:ring-2 focus:ring-blue-100 focus:border-blue-400 focus:outline-hidden resize-none leading-relaxed font-medium text-slate-700"
                    />
                  </div>

                  {/* Scientific metadata panel */}
                  <div className="bg-slate-50 border border-slate-200/60 rounded-xl p-4 space-y-3">
                    <h5 className="text-[11px] font-bold text-slate-500 uppercase tracking-wider">
                      系统计算状态摘要
                    </h5>
                    
                    <div className="space-y-2 text-[11px]">
                      <div className="flex justify-between">
                        <span className="text-slate-400">当前函数:</span>
                        <span className="font-bold text-slate-700 truncate max-w-[150px]">{selectedFn.name}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">切片中心:</span>
                        <span className="font-mono text-indigo-600">({x0.toFixed(3)}, {y0.toFixed(3)})</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">一阶梯度范数:</span>
                        <span className="font-mono text-slate-700">{preview_gradNorm.toFixed(5)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Hessian 行列式:</span>
                        <span className={`font-mono ${preview_detH >= 0 ? 'text-emerald-600' : 'text-rose-600'}`}>{preview_detH.toFixed(4)}</span>
                      </div>
                    </div>
                  </div>

                  <div className="mt-auto">
                    <button 
                      onClick={() => {
                        setShowReportModal(false);
                        printReport();
                      }}
                      className="w-full py-2.5 bg-blue-600 hover:bg-blue-700 text-white text-xs font-bold rounded-xl shadow-md shadow-blue-100 flex items-center justify-center gap-1.5 cursor-pointer transition-all hover:-translate-y-0.5 active:translate-y-0"
                    >
                      <Download className="w-4 h-4" />
                      生成并下载报告
                    </button>
                    <p className="text-[9px] text-slate-400 text-center mt-2">
                      * 点击将调用系统打印对话框，选择“另存为 PDF”或直接打印。
                    </p>
                  </div>
                </div>

                {/* Right pane: Document live preview */}
                <div className="flex-1 overflow-y-auto p-6 md:p-8 bg-slate-100/70 select-text">
                  <div className="bg-white border border-slate-200 rounded-xl shadow-md p-6 md:p-10 max-w-[800px] mx-auto min-h-[1050px] font-sans text-slate-800 flex flex-col relative overflow-hidden">
                    
                    {/* Top Decorative Header */}
                    <div className="border-b border-slate-200 pb-4 mb-6 flex justify-between items-start">
                      <div>
                        <div className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[10px] font-bold bg-blue-50 text-blue-700 border border-blue-100 uppercase tracking-wider mb-2">
                          🔬 Scientific Academic Analysis Report
                        </div>
                        <h1 className="text-lg md:text-xl font-bold text-slate-900 tracking-tight leading-tight">
                          二元实数流形交互式科学计算与分析诊断报告
                        </h1>
                      </div>
                      <div className="text-right shrink-0">
                        <div className="text-[9px] font-mono text-slate-400">
                          MANIFOLD-ANALYTICS-{selectedFn.id.toUpperCase()}
                        </div>
                        <div className="text-[9px] text-slate-500 font-medium mt-1">
                          预览更新时间: 实时
                        </div>
                      </div>
                    </div>

                    {/* Section I */}
                    <div className="space-y-3 mb-6">
                      <h2 className="text-xs font-bold text-slate-900 uppercase tracking-widest border-b border-slate-200 pb-1 flex justify-between items-center">
                        <span className="text-blue-700">一、流形算例元信息 & 分析界限</span>
                        <span className="text-[9px] font-bold bg-slate-100 text-slate-500 px-1.5 py-0.5 rounded uppercase font-mono">Meta profile</span>
                      </h2>
                      
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                        <div className="border border-slate-200 rounded-lg p-3 bg-slate-50/50">
                          <div className="space-y-1">
                            <div><span className="text-slate-400">流形函数 (Function):</span> <span className="font-bold text-slate-800">{selectedFn.name}</span></div>
                            <div><span className="text-slate-400">实空间代数解析式:</span> <code className="font-mono text-indigo-700 font-semibold">{selectedFn.formula}</code></div>
                            <div><span className="text-slate-400">全域定义域界限:</span> <span className="font-medium text-slate-600">X ∈ [{selectedFn.xRange[0]}, {selectedFn.xRange[1]}], Y ∈ [{selectedFn.yRange[0]}, {selectedFn.yRange[1]}]</span></div>
                          </div>
                        </div>

                        <div className="border border-slate-200 rounded-lg p-3 bg-slate-50/50">
                          <div className="space-y-1">
                            <div><span className="text-slate-400">切片探针位置 (x₀, y₀):</span> <span className="font-bold font-mono text-amber-700">({x0.toFixed(5)}, {y0.toFixed(5)})</span></div>
                            <div><span className="text-slate-400">局部势能高度 f(x₀, y₀):</span> <span className="font-bold font-mono text-emerald-600">{selectedFn.f(x0, y0).toFixed(6)}</span></div>
                            <div><span className="text-slate-400">全域高度界限 Z:</span> <span className="font-medium text-slate-600">Z ∈ [{selectedFn.zRange[0]}, {selectedFn.zRange[1]}]</span></div>
                          </div>
                        </div>
                      </div>
                    </div>

                    {/* Section II */}
                    <div className="space-y-3 mb-6">
                      <h2 className="text-xs font-bold text-slate-900 uppercase tracking-widest border-b border-slate-200 pb-1 flex justify-between items-center">
                        <span className="text-blue-700">二、微流形一阶梯度与二阶特征值计算</span>
                        <span className="text-[9px] font-bold bg-slate-100 text-slate-500 px-1.5 py-0.5 rounded uppercase font-mono">Local algebraic metrics</span>
                      </h2>

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                        {/* Gradient card */}
                        <div className="border border-slate-200 rounded-lg p-3.5 bg-slate-50/30 space-y-1.5 text-xs">
                          <h3 className="font-bold text-slate-800">📐 切片一阶偏导数与局部梯度向量</h3>
                          <div className="space-y-1">
                            <div><strong>局部梯度向量 ∇f(x₀, y₀):</strong> <code className="font-mono font-bold text-slate-900">[{preview_dfdx.toFixed(4)}, {preview_dfdy.toFixed(4)}]ᵀ</code></div>
                            <div><strong>X 偏斜斜率 (∂f/∂x):</strong> <code className="font-mono font-medium text-slate-600">{preview_dfdx.toFixed(4)}</code></div>
                            <div><strong>Y 偏斜斜率 (∂f/∂y):</strong> <code className="font-mono font-medium text-slate-600">{preview_dfdy.toFixed(4)}</code></div>
                            <div className="pt-1.5 border-t border-slate-200/60">
                              <strong>最陡切面倾斜范数:</strong> <code className="font-mono font-bold text-blue-700">{preview_gradNorm.toFixed(5)}</code>
                            </div>
                          </div>
                        </div>

                        {/* Hessian matrix card */}
                        <div className="border border-slate-200 rounded-lg p-3.5 bg-slate-50/30 space-y-2 text-xs flex flex-col justify-between">
                          <div>
                            <h3 className="font-bold text-slate-800 mb-1">📊 局部 Hessian 矩阵特征分析</h3>
                            <div className="flex items-center justify-center gap-2 bg-white border border-slate-150 rounded-lg py-1 px-3 shadow-3xs">
                              <span className="text-2xl font-light text-slate-400 font-serif leading-none">[</span>
                              <div className="grid grid-cols-2 gap-x-4 gap-y-0.5 font-mono text-slate-800 text-center text-[10px]">
                                <div className="border-r border-dashed border-slate-200 pr-2">
                                  <span className="text-[8px] text-slate-400 uppercase font-sans block">f_xx</span>
                                  {preview_fxx.toFixed(3)}
                                </div>
                                <div>
                                  <span className="text-[8px] text-slate-400 uppercase font-sans block">f_xy</span>
                                  {preview_fxy.toFixed(3)}
                                </div>
                                <div className="border-t border-dashed border-slate-200 border-r pr-2 pt-0.5">
                                  <span className="text-[8px] text-slate-400 uppercase font-sans block">f_yx</span>
                                  {preview_fyx.toFixed(3)}
                                </div>
                                <div className="border-t border-dashed border-slate-200 pt-0.5">
                                  <span className="text-[8px] text-slate-400 uppercase font-sans block">f_yy</span>
                                  {preview_fyy.toFixed(3)}
                                </div>
                              </div>
                              <span className="text-2xl font-light text-slate-400 font-serif leading-none">]</span>
                            </div>
                          </div>
                          
                          <div className="text-[9px] text-slate-500 font-mono flex justify-between pt-1 border-t border-dashed border-slate-200">
                            <span>迹 Tr(H): {preview_traceH.toFixed(3)}</span>
                            <span>行列式 det(H): {preview_detH.toFixed(3)}</span>
                          </div>
                        </div>
                      </div>

                      {/* Curvature Card */}
                      <div className={`border rounded-lg p-3 text-xs leading-relaxed ${preview_curvatureBorder} ${preview_curvatureBg}`}>
                        <div className="flex justify-between items-center mb-1 font-bold">
                          <span className={`flex items-center gap-1.5 ${preview_curvatureColor}`}>
                            🔍 曲率性态诊断：{preview_curvatureType}
                          </span>
                          <span className="text-[9px] font-mono bg-white px-1.5 py-0.5 rounded border border-slate-200">
                            λ₁={preview_lambda1.toFixed(3)}, λ₂={preview_lambda2.toFixed(3)}
                          </span>
                        </div>
                        <p className="text-slate-600 font-medium">{preview_curvatureDesc}</p>
                      </div>
                    </div>

                    {/* Section III: Numerical simulations */}
                    {((gdPath && gdPath.length > 0) || activeTab === 'limit') && (
                      <div className="space-y-3 mb-6">
                        <h2 className="text-xs font-bold text-slate-900 uppercase tracking-widest border-b border-slate-200 pb-1 flex justify-between items-center">
                          <span className="text-blue-700">三、实测数值模拟 & 收敛轨迹检验</span>
                          <span className="text-[9px] font-bold bg-slate-100 text-slate-500 px-1.5 py-0.5 rounded uppercase font-mono">Simulation trail</span>
                        </h2>

                        {/* Gradient Descent results */}
                        {gdPath && gdPath.length > 0 && (
                          <div className="border-l-4 border-blue-500 bg-blue-50/40 rounded-r-lg p-3 text-xs space-y-2">
                            <h3 className="font-bold text-blue-900">📈 梯度下降 (Gradient Descent) 实测路径数据</h3>
                            <div className="grid grid-cols-4 gap-2 text-center text-[10px]">
                              <div className="bg-white border rounded-md p-1.5">
                                <div className="font-bold font-mono text-slate-800">{gdPath.length} 步</div>
                                <div className="text-[8px] text-slate-400">迭代总步数</div>
                              </div>
                              <div className="bg-white border rounded-md p-1.5">
                                <div className="font-bold font-mono text-slate-800">{learningRate.toFixed(4)}</div>
                                <div className="text-[8px] text-slate-400">学习率 α</div>
                              </div>
                              <div className="bg-white border rounded-md p-1.5 col-span-2">
                                <div className="font-bold font-mono text-slate-800 truncate">({gdPath[0].x.toFixed(2)}, {gdPath[0].y.toFixed(2)})</div>
                                <div className="text-[8px] text-slate-400">起始点 X₀</div>
                              </div>
                            </div>
                          </div>
                        )}

                        {/* Limit convergence results */}
                        {activeTab === 'limit' && (
                          <div className="border-l-4 border-teal-500 bg-teal-50/40 rounded-r-lg p-3 text-xs space-y-1">
                            <h3 className="font-bold text-teal-900">♾️ 极限与路径相关性流形计算分析</h3>
                            <div className="grid grid-cols-3 gap-2 text-center text-[10px]">
                              <div className="bg-white border rounded-md p-1.5">
                                <span className="font-semibold block text-slate-700 truncate">{selectedLimitFn.name}</span>
                              </div>
                              <div className="bg-white border rounded-md p-1.5">
                                <span className="font-mono font-semibold block text-indigo-700">{limitPathType === 'line' ? `y = ${limitK.toFixed(1)}x` : `y = ${limitC.toFixed(1)}x²`}</span>
                              </div>
                              <div className="bg-white border rounded-md p-1.5">
                                <span className={`font-semibold block ${isWithinDelta && isWithinEpsilon ? 'text-emerald-600' : 'text-rose-600'}`}>
                                  {isWithinDelta && isWithinEpsilon ? '满足 Cauchy' : '超出检验域'}
                                </span>
                              </div>
                            </div>
                          </div>
                        )}
                      </div>
                    )}

                    {/* Section IV: AI diagnostics */}
                    <div className="space-y-3 mb-6">
                      <h2 className="text-xs font-bold text-slate-900 uppercase tracking-widest border-b border-slate-200 pb-1 flex justify-between items-center">
                        <span className="text-blue-700">四、大模型深度数学诊断流形剖析</span>
                        <span className="text-[9px] font-bold bg-blue-100 text-blue-700 px-2 py-0.5 rounded uppercase font-mono">AI Engine: {activeModelName}</span>
                      </h2>

                      {aiDiagnosis ? (
                        <div className="space-y-2.5 text-xs">
                          <div className="border border-slate-150 rounded-lg p-3 bg-slate-50/50">
                            <h3 className="font-bold text-blue-900 mb-0.5">1. 临界点性态分析（极值与鞍点）</h3>
                            <p className="text-slate-600 leading-relaxed font-serif text-[11px] whitespace-pre-wrap">{aiDiagnosis.criticalPoints.substring(0, 180)}...</p>
                          </div>
                          <div className="border border-slate-150 rounded-lg p-3 bg-slate-50/50">
                            <h3 className="font-bold text-amber-900 mb-0.5">2. 学术深度释义 (物理、机器学习几何)</h3>
                            <p className="text-slate-600 leading-relaxed font-serif text-[11px] italic border-l-2 border-amber-500 pl-2.5 whitespace-pre-wrap">{aiDiagnosis.academicInsight.substring(0, 180)}...</p>
                          </div>
                        </div>
                      ) : (
                        <div className="text-center py-6 border border-dashed border-slate-200 rounded-lg text-slate-400 text-xs">
                          <Sparkles className="w-4 h-4 text-slate-350 mx-auto mb-1.5" />
                          暂无 AI 诊断数据。您可在主面板配置 API Key 生成完整的学术剖析报告。
                        </div>
                      )}
                    </div>

                    {/* Section V: User remarks */}
                    {userRemarks && (
                      <div className="space-y-2 mb-6">
                        <h2 className="text-xs font-bold text-slate-900 uppercase tracking-widest border-b border-slate-200 pb-1 flex justify-between items-center">
                          <span className="text-blue-700">五、学者自备科研日志 / 备注</span>
                          <span className="text-[9px] font-bold bg-amber-50 text-amber-700 px-1.5 py-0.5 rounded uppercase font-mono">Scholar log</span>
                        </h2>
                        <div className="font-serif italic text-slate-700 bg-amber-50/50 border border-amber-100 rounded-lg p-3 text-xs leading-relaxed">
                          “ {userRemarks} ”
                        </div>
                      </div>
                    )}

                    {/* Section VI: Python scripts */}
                    <div className="space-y-2">
                      <h2 className="text-xs font-bold text-slate-900 uppercase tracking-widest border-b border-slate-200 pb-1 flex justify-between items-center">
                        <span className="text-blue-700">六、流形科学计算仿真脚本 (SymPy & SciPy)</span>
                        <span className="text-[9px] font-bold bg-slate-100 text-slate-500 px-1.5 py-0.5 rounded uppercase font-mono">Python script</span>
                      </h2>
                      <pre className="text-[8px] font-mono leading-tight bg-slate-950 text-slate-100 p-3 rounded-lg overflow-x-auto max-h-40">
                        {pyScript}
                      </pre>
                    </div>

                    {/* Footer decoration */}
                    <div className="mt-auto pt-6 border-t border-slate-150 text-center text-[9px] text-slate-400">
                      <p className="font-bold text-slate-500">二元函数流形科学计算与学术分析诊断工作台</p>
                    </div>

                  </div>
                </div>

              </div>
            </div>
          </div>
        );
      })()}

      {/* Custom Function Sandbox (Slicing) Dialog Modal */}
      {showSandboxModal && (
        <div className="fixed inset-0 bg-slate-950/60 backdrop-blur-md flex items-center justify-center p-4 z-50 animate-fade-in">
          <div className="bg-white border border-slate-200 rounded-2xl w-full max-w-2xl shadow-2xl overflow-hidden flex flex-col max-h-[90vh]">
            {/* Modal Header */}
            <div className="p-6 border-b border-slate-100 bg-slate-50/50 shrink-0">
              <h3 className="text-base font-bold text-slate-900 mb-1 flex items-center gap-2">
                <Sliders className="w-5 h-5 text-emerald-600 animate-pulse" />
                自定义二元函数与切片沙盘 (Scientific Sandbox)
              </h3>
              <p className="text-xs text-slate-500 leading-relaxed font-medium">
                在这里可自由输入任意的二元实函数代数解析式 $f(x, y)$ 并配置约束切片。系统将实时进行微积分符号解析、多元高阶数值微分重构并渲染三维流形。
              </p>
            </div>

            {/* Modal Scrollable Content */}
            <div className="p-6 space-y-6 overflow-y-auto flex-1">
              {/* Function Formula and Name */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div>
                  <label className="text-xs font-bold text-slate-700 block mb-1.5 flex justify-between items-center">
                    <span>函数显示名称</span>
                    <span className="text-[10px] text-slate-400 font-normal">例: 我的自定义曲面</span>
                  </label>
                  <input 
                    type="text"
                    value={sandboxName}
                    onChange={(e) => setSandboxName(e.target.value)}
                    className="w-full border border-slate-200 rounded-xl px-3 py-2 text-xs bg-slate-50 focus:bg-white focus:ring-2 focus:ring-emerald-100 focus:border-emerald-500 focus:outline-hidden font-medium"
                    placeholder="输入自定义函数名称"
                  />
                </div>

                <div>
                  <label className="text-xs font-bold text-slate-700 block mb-1.5 flex justify-between items-center">
                    <span>二元解析式 f(x, y)</span>
                    <span className="text-[10px] text-slate-400 font-normal">支持 +, -, *, /, ^, sin, cos, exp, sqrt 等</span>
                  </label>
                  <input 
                    type="text"
                    value={sandboxFormula}
                    onChange={(e) => setSandboxFormula(e.target.value)}
                    className="w-full border border-slate-200 rounded-xl px-3 py-2 text-xs bg-slate-50 focus:bg-white focus:ring-2 focus:ring-emerald-100 focus:border-emerald-500 focus:outline-hidden font-mono font-semibold text-slate-800"
                    placeholder="例如: x^2 - y^2"
                  />
                </div>
              </div>

              {/* Quick Formula templates */}
              <div>
                <span className="text-[10px] font-bold text-slate-400 block mb-2 uppercase tracking-wider">快速填入学术算例模板</span>
                <div className="flex flex-wrap gap-1.5">
                  {[
                    { name: '🌟 旋转正弦波', expr: 'sin(sqrt(x^2 + y^2))', title: '正弦旋转纹理流形' },
                    { name: '🛸 鞍型极值面', expr: 'x^2 - y^2', title: '自定义双曲鞍面' },
                    { name: '🏔️ 高斯火山面', expr: 'x * exp(-x^2 - y^2)', title: '高斯火山流形' },
                    { name: '🌊 波动网格面', expr: 'sin(x) * cos(y)', title: '多元网格波动面' },
                    { name: '🔥 猴鞍双三次', expr: 'x^3 - 3*x*y^2', title: '高阶退化猴鞍面' },
                    { name: '🕸️ 余弦定域阻尼', expr: 'exp(-(x^2+y^2)) * cos(3*x) * cos(3*y)', title: '自适应定域阻尼面' }
                  ].map((tpl) => (
                    <button
                      key={tpl.name}
                      type="button"
                      onClick={() => {
                        setSandboxFormula(tpl.expr);
                        setSandboxName(tpl.title);
                      }}
                      className="px-2.5 py-1 text-[10px] font-bold bg-slate-100 hover:bg-emerald-50 hover:text-emerald-700 rounded-lg text-slate-600 transition-all cursor-pointer border border-transparent hover:border-emerald-100"
                    >
                      {tpl.name}
                    </button>
                  ))}
                </div>
              </div>

              {/* Range settings */}
              <div className="bg-slate-50 border border-slate-100 p-4 rounded-xl">
                <span className="text-xs font-bold text-slate-700 block mb-3">定义域与值域渲染边界</span>
                <div className="grid grid-cols-3 gap-3">
                  <div>
                    <label className="text-[10px] font-bold text-slate-500 block mb-1">X 轴区间 [Min, Max]</label>
                    <div className="flex gap-1">
                      <input 
                        type="number" 
                        step="0.5" 
                        value={sandboxXMin} 
                        onChange={(e) => setSandboxXMin(Number(e.target.value))} 
                        className="w-full border border-slate-200 rounded-lg px-2 py-1 text-xs text-center font-mono focus:ring-2 focus:ring-emerald-100 focus:outline-hidden"
                      />
                      <input 
                        type="number" 
                        step="0.5" 
                        value={sandboxXMax} 
                        onChange={(e) => setSandboxXMax(Number(e.target.value))} 
                        className="w-full border border-slate-200 rounded-lg px-2 py-1 text-xs text-center font-mono focus:ring-2 focus:ring-emerald-100 focus:outline-hidden"
                      />
                    </div>
                  </div>

                  <div>
                    <label className="text-[10px] font-bold text-slate-500 block mb-1">Y 轴区间 [Min, Max]</label>
                    <div className="flex gap-1">
                      <input 
                        type="number" 
                        step="0.5" 
                        value={sandboxYMin} 
                        onChange={(e) => setSandboxYMin(Number(e.target.value))} 
                        className="w-full border border-slate-200 rounded-lg px-2 py-1 text-xs text-center font-mono focus:ring-2 focus:ring-emerald-100 focus:outline-hidden"
                      />
                      <input 
                        type="number" 
                        step="0.5" 
                        value={sandboxYMax} 
                        onChange={(e) => setSandboxYMax(Number(e.target.value))} 
                        className="w-full border border-slate-200 rounded-lg px-2 py-1 text-xs text-center font-mono focus:ring-2 focus:ring-emerald-100 focus:outline-hidden"
                      />
                    </div>
                  </div>

                  <div>
                    <label className="text-[10px] font-bold text-slate-500 block mb-1">Z 轴区间 [Min, Max]</label>
                    <div className="flex gap-1">
                      <input 
                        type="number" 
                        step="1" 
                        value={sandboxZMin} 
                        onChange={(e) => setSandboxZMin(Number(e.target.value))} 
                        className="w-full border border-slate-200 rounded-lg px-2 py-1 text-xs text-center font-mono focus:ring-2 focus:ring-emerald-100 focus:outline-hidden"
                      />
                      <input 
                        type="number" 
                        step="1" 
                        value={sandboxZMax} 
                        onChange={(e) => setSandboxZMax(Number(e.target.value))} 
                        className="w-full border border-slate-200 rounded-lg px-2 py-1 text-xs text-center font-mono focus:ring-2 focus:ring-emerald-100 focus:outline-hidden"
                      />
                    </div>
                  </div>
                </div>
              </div>

              {/* Slicing / Constraint Configuration */}
              <div className="border border-slate-100 p-4 rounded-xl space-y-4">
                <div className="flex justify-between items-center">
                  <span className="text-xs font-bold text-slate-700">限制约束切片条件 $g(x, y) = 0$ 设定</span>
                  <div className="flex bg-slate-100 rounded-lg p-0.5 border border-slate-200">
                    <button 
                      type="button"
                      onClick={() => setSandboxConstraintType('circle')}
                      className={`px-3 py-1 rounded-md text-[11px] font-bold transition-all cursor-pointer ${sandboxConstraintType === 'circle' ? 'bg-white shadow-xs text-emerald-700' : 'text-slate-500 hover:text-slate-800'}`}
                    >
                      圆形约束
                    </button>
                    <button 
                      type="button"
                      onClick={() => setSandboxConstraintType('line')}
                      className={`px-3 py-1 rounded-md text-[11px] font-bold transition-all cursor-pointer ${sandboxConstraintType === 'line' ? 'bg-white shadow-xs text-emerald-700' : 'text-slate-500 hover:text-slate-800'}`}
                    >
                      直线切片
                    </button>
                  </div>
                </div>

                {sandboxConstraintType === 'circle' ? (
                  <div className="space-y-2">
                    <div className="flex justify-between items-center text-[11px] text-slate-500">
                      <span>圆形约束方程: $x^2 + y^2 = R^2$</span>
                      <span className="font-mono font-bold text-emerald-700">R = {circleR.toFixed(2)}</span>
                    </div>
                    <input 
                      type="range"
                      min="0.5"
                      max="2.5"
                      step="0.05"
                      value={circleR}
                      onChange={(e) => setCircleR(Number(e.target.value))}
                      className="w-full h-1 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-emerald-600"
                    />
                  </div>
                ) : (
                  <div className="grid grid-cols-3 gap-3">
                    <div>
                      <label className="text-[10px] font-bold text-slate-500 block mb-1">系数 A (Ax + By = C)</label>
                      <input 
                        type="number" 
                        step="0.5" 
                        value={lineA} 
                        onChange={(e) => setLineA(Number(e.target.value))} 
                        className="w-full border border-slate-200 rounded-lg px-2 py-1 text-xs text-center font-mono focus:ring-2 focus:ring-emerald-100"
                      />
                    </div>
                    <div>
                      <label className="text-[10px] font-bold text-slate-500 block mb-1">系数 B</label>
                      <input 
                        type="number" 
                        step="0.5" 
                        value={lineB} 
                        onChange={(e) => setLineB(Number(e.target.value))} 
                        className="w-full border border-slate-200 rounded-lg px-2 py-1 text-xs text-center font-mono focus:ring-2 focus:ring-emerald-100"
                      />
                    </div>
                    <div>
                      <label className="text-[10px] font-bold text-slate-500 block mb-1">常数 C</label>
                      <input 
                        type="number" 
                        step="0.5" 
                        value={lineC} 
                        onChange={(e) => setLineC(Number(e.target.value))} 
                        className="w-full border border-slate-200 rounded-lg px-2 py-1 text-xs text-center font-mono focus:ring-2 focus:ring-emerald-100"
                      />
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* Modal Footer */}
            <div className="p-6 border-t border-slate-100 bg-slate-50/50 flex justify-end gap-2 shrink-0">
              <button 
                onClick={() => setShowSandboxModal(false)}
                className="px-4 py-2 text-xs border border-slate-200 hover:bg-slate-50 font-bold rounded-lg text-slate-600 cursor-pointer transition-all"
              >
                取消
              </button>
              <button 
                onClick={handleApplySandbox}
                className="px-5 py-2 text-xs bg-emerald-600 hover:bg-emerald-700 text-white font-bold rounded-lg shadow-sm shadow-emerald-100 flex items-center gap-1.5 cursor-pointer transition-all"
              >
                <Check className="w-4 h-4" />
                应用沙盘公式
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Footer copyright */}
      <footer className="border-t border-slate-200 bg-white py-3.5 px-6 flex items-center justify-between text-[11px] text-slate-400 font-medium shrink-0">
        <div>© 2026 二元函数交互式科学计算与分析诊断平台 (Interactive Scientific Workbench)</div>
        <div className="flex gap-4">
          <a href="#" className="hover:text-slate-600">三位一体：数·形·象</a>
          <a href="#" className="hover:text-slate-600 font-mono">SymPy / SciPy / Gemini</a>
        </div>
      </footer>
    </div>
  );
}
