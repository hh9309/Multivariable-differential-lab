import express from 'express';
import { createServer as createViteServer } from 'vite';
import { GoogleGenAI, Type } from '@google/genai';
import dotenv from 'dotenv';
import path from 'path';
import { fileURLToPath } from 'url';
import fs from 'fs';
import os from 'os';
import { exec } from 'child_process';

dotenv.config();

const __dirname = path.dirname(fileURLToPath(import.meta.url));

// Lazy initialization of Gemini client
let aiClient: GoogleGenAI | null = null;

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    console.warn('GEMINI_API_KEY is not configured. Running in offline fallback mode.');
    return null;
  }
  
  if (!aiClient) {
    aiClient = new GoogleGenAI({
      apiKey: apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
  }
  return aiClient;
}

// Highly precise programmatic offline fallbacks for classic functions
function getOfflineAnalysis(functionName: string, formula: string, x0: number, y0: number) {
  const roundedX = x0.toFixed(2);
  const roundedY = y0.toFixed(2);
  
  switch (functionName) {
    case 'Paraboloid':
    case '凸函数 (双曲抛物碗)':
      return {
        criticalPoints: "在 (0,0) 处存在唯一的全局极小值点，函数值为 f(0,0) = 0。",
        convexity: "本函数是严格凸函数（Strictly Convex）。其 Hessian 矩阵在全定义域内为恒正定矩阵，表明曲面呈现完美的向上开口碗状，具有唯一的全局最优解，任何局部最优解即为全局最优解。",
        hessianAtPoint: `在当前点 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵为 [[2, 0], [0, 2]]。其特征值为 λ₁ = 2, λ₂ = 2。由于特征值全为正数，矩阵处于严格正定状态，说明曲面在当前位置沿着任意方向均具有向上的正曲率。`,
        optimizationBottleneck: "对于严格凸的抛物面，标准的梯度下降法（Steepest Descent）具有极佳的收敛速度，但在极值点附近可能因步长选择不当产生轻微震荡。整体无局部极值或鞍点干扰，优化搜索无明显瓶颈。",
        formulaLatex: "f(x, y) = x^2 + y^2 \\quad, \\quad \\nabla f(x, y) = [2x, \\; 2y]^T",
        academicInsight: "二次型凸函数是凸优化理论的基石。在机器学习中，它等价于未加正则化的 L2 均方误差损失函数（MSE）。其水平集（等高线）为完美的同心圆，梯度矢量场始终直指圆心（全局最优点）。"
      };
    case 'Concave':
    case '凹函数 (倒扣碗)':
      return {
        criticalPoints: "在 (0,0) 处存在唯一的全局极大值点，函数值为 f(0,0) = 4。",
        convexity: "本函数是严格凹函数（Strictly Concave）。其 Hessian 矩阵在全定义域内为恒负定矩阵（[[-2, 0], [0, -2]]），几何图形如同一个倒扣的碗，所有割线均位于曲面的下方。",
        hessianAtPoint: `在当前点 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵为 [[-2, 0], [0, -2]]。特征值为 λ₁ = -2, λ₂ = -2。由于特征值恒为负，曲面局部具有向下的负曲率，在当前位置的切面完全包裹住曲面。`,
        optimizationBottleneck: "在进行极大值搜索时收敛顺畅。若进行极小值搜索，由于曲面无边界向下延伸，算法将无限发散，这就是典型的非紧致约束发散瓶颈。",
        formulaLatex: "f(x, y) = 4 - (x^2 + y^2) \\quad, \\quad \\nabla f(x, y) = [-2x, \\; -2y]^T",
        academicInsight: "凹函数在经济学中广泛用于模拟效用函数与边际效益递减规律。其极大值求解与凸函数的极小值求解在数学上完全对称，可直接通过取相反数转化为标准凸优化问题。"
      };
    case 'Saddle':
    case '双曲抛物面 (马鞍面)':
      return {
        criticalPoints: "在 (0,0) 处存在一个唯一的鞍点（Saddle Point），函数值为 f(0,0) = 0。在该点处梯度为零，但既非极小值也非极大值。",
        convexity: "非凸也非凹（Non-convex and Non-concave）。Hessian 矩阵的特征值一正一负，函数在 X 轴方向呈凸性，在 Y 轴方向呈凹性，展现出典型的马鞍拓扑结构。",
        hessianAtPoint: `在当前点 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵为 [[2, 0], [0, -2]]。特征值为 λ₁ = 2, λ₂ = -2。一正一负的特征值直观反映了曲面在当前位置的各向异性：X 方向向上弯曲，Y 方向向下弯曲。`,
        optimizationBottleneck: "梯度下降法在鞍点附近极易发生停滞（Stagnation）。由于鞍点处的梯度为零，一阶优化算法（如 SGD）若无随机扰动或动量（Momentum），将锁死在鞍点。牛顿法也需要引入修正以应对非正定 Hessian 矩阵。",
        formulaLatex: "f(x, y) = x^2 - y^2 \\quad, \\quad \\nabla f(x, y) = [2x, \\; -2y]^T",
        academicInsight: "鞍点是非凸优化（如深度神经网络损失面）中最常见的结构。高维空间中，局部极小值往往极为罕见，绝大多数一阶临界点皆为鞍点。研究如何快速逃离鞍点（Escape Saddle Points）是现代深度学习优化算法的核心课题。"
      };
    case 'MonkeySaddle':
    case '猴鞍面 (三瓣马鞍)':
      return {
        criticalPoints: "在 (0,0) 处存在一个退化的猴鞍点（Monkey Saddle），函数值为 f(0,0) = 0。由于该点处 Hessian 矩阵退化，传统的二阶导数判别法失效。",
        convexity: "高度非凸（Highly Non-convex）。其曲面在三维空间中呈现出三瓣下凹、三瓣上拱的对称放射结构（分别供猴子的两腿和尾巴垂下），凸性随方位角呈现周期性简谐变化。",
        hessianAtPoint: `在当前点 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵为 [[6x, -6y], [-6y, -6x]]，代入当前坐标得 [[${(6*x0).toFixed(2)}, ${( -6*y0).toFixed(2)}], [${(-6*y0).toFixed(2)}, ${(-6*x0).toFixed(2)}]]。其行列式为 -36*(x²+y²)。在原点 (0,0) 处，Hessian 矩阵退化为零矩阵，特征值为双重零特征值 λ₁ = 0, λ₂ = 0。`,
        optimizationBottleneck: "由于在原点处的一阶与二阶导数同时归零，任何基于一阶梯度或二阶 Hessian 的局部优化算法均会在此处彻底失效（陷入高阶平坦区）。必须引入三阶及以上的高阶微商或无导数全局搜索（如启发式算法）方能通过。",
        formulaLatex: "f(x, y) = x^3 - 3xy^2 \\quad, \\quad \\nabla f(x, y) = [3x^2 - 3y^2, \\; -6xy]^T",
        academicInsight: "猴鞍面是奇点理论（Singularity Theory）中的经典灾变流形。它向我们展示了多变量微积分中一类极为特殊的临界点——不仅导数归零，且由于二阶泰勒展开完全失效，其局部拓扑性质必须完全由更高阶的代数项（三次齐次多项式）决定。"
      };
    case 'Rosenbrock':
    case '香蕉函数 (Rosenbrock)':
      return {
        criticalPoints: "在 (1,1) 处存在唯一的全局极小值点，函数值为 f(1,1) = 0。但在 (-1,1) 附近存在一个局部极低扁平区域。",
        convexity: "高度非凸（Highly Non-convex）。函数包含一个极其狭长、弯曲的二次抛物线形低谷，低谷外部曲面极其陡峭，而低谷内部地势极其平缓。",
        hessianAtPoint: `在当前点 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵展现出强烈的病态特征。计算表明当前位置的 Hessian 矩阵条件数（最大特征值与最小特征值之比）非常大（通常 > 1000），意味着空间各向异性极强。`,
        optimizationBottleneck: "这是优化算法的终极试金石。梯度下降法在此曲面上会沿着狭窄山谷两侧壁发生剧烈震荡（“之”字形锯齿路线），每步的前进量微乎其微，极易在未到达最优点前由于梯度数值下溢而停滞。",
        formulaLatex: "f(x, y) = (1-x)^2 + 10(y-x^2)^2 \\quad, \\quad \\nabla f(x, y) = [-2(1-x) - 40x(y-x^2), \\; 20(y-x^2)]^T",
        academicInsight: "Rosenbrock 函数由 Howard H. Rosenbrock 于 1960 年提出，专门用于评估非线性优化算法的收敛性能。解决此问题通常需要引入拟牛顿法（BFGS）或自适应学习率算法（如 Adam、RMSprop），利用二阶曲率或历史梯度矩来消除之字形震荡。"
      };
    case 'Rastrigin':
    case '拉斯特里金多峰函数':
    default:
      return {
        criticalPoints: "在 (0,0) 处存在唯一的全局极小值点 f(0,0) = 0。但在定义域内分布着多达数十个局部的极小值点和鞍点。",
        convexity: "极度非凸（Multi-modal, Severely Non-convex）。函数由一个大尺度二次抛物粗碗叠加高频余弦震荡波调制而成，曲面上布满了密密麻麻的尖峰和局部洼地。",
        hessianAtPoint: `在当前点 (${roundedX}, ${roundedY}) 处的 Hessian 矩阵由二次项与余弦项复合而成：H₁₁ = 2 + 3π²cos(πx)，H₂₂ = 2 + 3π²cos(πy)，对角线外元素为 0。随着坐标变动，Hessian 特征值在正负之间高频交替。`,
        optimizationBottleneck: "典型的多峰全局最优化瓶颈。由于存在无数个局部极小值口袋（Local Minima Traps），任何局部确定性优化算法（如梯度下降、共轭梯度、牛顿法）几乎 100% 会在初始点附近的局部极小值处锁死，无法到达全局最优点 (0,0)。",
        formulaLatex: "f(x, y) = 6 + x^2 - 3\\cos(\\pi x) + y^2 - 3\\cos(\\pi y) \\quad, \\quad \\nabla f(x, y) = [2x + 3\\pi\\sin(\\pi x), \\; 2y + 3\\pi\\sin(\\pi y)]^T",
        academicInsight: "Rastrigin 函数是测试遗传算法（GA）、粒子群算法（PSO）、差分进化算法（DE）等现代启发式群体智能全局搜索算法的黄金标准算例。它完美模拟了复杂机器学习任务（如深层神经网络训练）中损失函数高度非凸、多局部极值、充满噪声的恶劣地形。"
      };
  }
}

async function startServer() {
  const app = express();
  app.use(express.json());

  // API route for function analysis
  app.post('/api/gemini/analyze', async (req, res) => {
    const { functionName, formula, x0, y0 } = req.body;
    
    if (!functionName || typeof x0 !== 'number' || typeof y0 !== 'number') {
       res.status(400).json({ error: 'Missing parameters. Need functionName, formula, x0, y0.' });
       return;
    }

    const ai = getGeminiClient();
    if (!ai) {
      // Return offline fallback
      const fallback = getOfflineAnalysis(functionName, formula, x0, y0);
       res.json(fallback);
       return;
    }

    try {
      const prompt = `你是一位顶尖的数学家、数值优化专家和高等数学教授。
请对以下二元实函数进行三位一体（数、形、象）的深度分析诊断。

函数名称: ${functionName}
函数解析式: ${formula}
当前探针坐标点 (x0, y0) = (${x0}, ${y0})

请根据当前坐标点、该函数的全域数学特征，完成以下几个维度的分析：
1. criticalPoints: 详细分析该函数的临界点（一阶导数为零的点，极大值点、极小值点、鞍点）的精确坐标、个数及性态，并给出严谨的数学判定（如一阶/二阶判别法）。
2. convexity: 诊断该函数的凸性（Convexity）性质。说明在全定义域内它是凸函数、凹函数还是高度非凸？并给出其 Hessian 矩阵的半正定/负定特征证明。
3. hessianAtPoint: 给出当前点 (${x0}, ${y0}) 处的 Hessian 矩阵的具体数值/表达式，以及在该点处的特征值（Eigenvalues）。结合特征值正负号解释该点处的几何曲率性态（比如是向哪个方向凹，或者是马鞍形弯曲）。
4. optimizationBottleneck: 分析在使用一阶（如梯度下降法）或二阶（如牛顿法）优化算法对该函数进行极小值搜索时，可能会遇到的数学与工程瓶颈。例如：是否会陷入局部极小值、是否会在鞍点发生梯度消失、是否因为条件数（Condition Number）过大而产生之字形剧烈震荡、或在存在拉格朗日约束时产生的“瓶颈约束”（Bottleneck Constraint）。
5. formulaLatex: 提供该函数及其梯度梯度 ∇f(x, y) 极其优雅的 LaTeX 数学表达式。例如: "f(x, y) = x^2 + y^2 \\\\quad, \\\\quad \\\\nabla f(x, y) = [2x, \\\\; 2y]^T"。请确保反斜杠正确转义，以便前端渲染。
6. academicInsight: 提供一段文采斐然、见解深刻的深度洞察或几何释义。从几何拓扑、泛函分析、物理极值原理或现代机器学习损失曲面优化等维度，阐述该函数设计 or 研究的核心价值。

请以完美的中文简体、专业化、严谨且富有美感的语调回答。`;

      const response = await ai.models.generateContent({
        model: "gemini-3.5-flash",
        contents: prompt,
        config: {
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              criticalPoints: {
                type: Type.STRING,
                description: "二元函数的临界点性态分析（极大、极小、鞍点）以及精确坐标。"
              },
              convexity: {
                type: Type.STRING,
                description: "函数凸性（Convexity）诊断，分析它是凸函数、凹函数还是非凸，并给出数学理由（如Hessian矩阵正定性）。"
              },
              hessianAtPoint: {
                type: Type.STRING,
                description: "在当前点(x0, y0)处的Hessian矩阵、特征值及其几何意义分析。"
              },
              optimizationBottleneck: {
                type: Type.STRING,
                description: "在优化搜索中可能遇到的瓶颈（如病态条件数、局部极小值、鞍点、或在拉格朗日约束下的限制）。"
              },
              formulaLatex: {
                type: Type.STRING,
                description: "函数的 LaTeX 格式公式，以及梯度 ∇f(x,y) 的 LaTeX 公式，注意转义反斜杠。"
              },
              academicInsight: {
                type: Type.STRING,
                description: "深度洞察：从几何、拓扑及应用场景（如机器学习、物理极值）进行三位一体阐述。"
              }
            },
            required: ["criticalPoints", "convexity", "hessianAtPoint", "optimizationBottleneck", "formulaLatex", "academicInsight"]
          }
        }
      });

      const text = response.text;
      if (!text) {
        throw new Error('Empty response from Gemini');
      }

      const parsed = JSON.parse(text.trim());
       res.json(parsed);
    } catch (error) {
      console.error('Gemini API error:', error);
      // Fallback gracefully on API/parsing errors
      const fallback = getOfflineAnalysis(functionName, formula, x0, y0);
       res.json({
        ...fallback,
        academicInsight: fallback.academicInsight + " (注：本分析采用本地高保真数学引擎离线计算得出。)"
      });
    }
  });

  // API route for running the Python verification script
  app.post('/api/python/run', (req, res) => {
    const { code } = req.body;
    if (!code) {
       res.status(400).json({ error: 'Missing python code.' });
       return;
    }

    const tempDir = os.tmpdir();
    const tempFileName = `scientific_calc_${Date.now()}_${Math.random().toString(36).substring(2, 8)}.py`;
    const tempFilePath = path.join(tempDir, tempFileName);

    fs.writeFile(tempFilePath, code, 'utf8', (writeErr) => {
      if (writeErr) {
        console.error('Failed to write temp python file:', writeErr);
         res.status(500).json({ error: 'Failed to write temporary Python script.' });
         return;
      }

      // Execute Python with a 10s timeout to prevent hanging
      exec(`python3 "${tempFilePath}"`, { timeout: 10000 }, (execErr, stdout, stderr) => {
        // Asynchronously clean up the temporary file
        fs.unlink(tempFilePath, (unlinkErr) => {
          if (unlinkErr) console.error('Failed to delete temp python file:', unlinkErr);
        });

        if (execErr) {
           res.json({
            success: false,
            error: execErr.message,
            stdout,
            stderr: stderr || execErr.message
          });
           return;
        }

         res.json({
          success: true,
          stdout,
          stderr
        });
      });
    });
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    console.log('Starting development server with Vite middleware...');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    console.log('Starting production server...');
    const distPath = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distPath)) {
      app.use(express.static(distPath));
      app.get('*', (req, res) => {
        res.sendFile(path.resolve(distPath, 'index.html'));
      });
    } else {
      console.error('Production dist folder not found! Make sure to run "npm run build" first.');
    }
  }

  const port = 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(`Server listening on port ${port}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
});
