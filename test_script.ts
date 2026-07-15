import { generatePythonScript, FUNCTIONS_DB } from './src/mathUtils';
import * as fs from 'fs';
import { execSync } from 'child_process';

console.log(`Starting comprehensive verification for all ${FUNCTIONS_DB.length} functions...`);

for (const fn of FUNCTIONS_DB) {
  console.log("\n" + "=".repeat(50));
  console.log("Verifying function:", fn.name);
  console.log("=".repeat(50));
  
  const x0 = fn.x0;
  const y0 = fn.y0;
  
  const script = generatePythonScript(fn, x0, y0);
  fs.writeFileSync('test_calc.py', script);
  
  try {
    const output = execSync('python3 test_calc.py').toString();
    console.log("-> RUN SUCCESS!");
    // Print first few lines of output
    const lines = output.split('\n');
    console.log(lines.slice(0, 10).join('\n'));
    console.log("...");
    console.log(lines.slice(-5).join('\n'));
  } catch (error: any) {
    console.error("-> RUN FAILED for function:", fn.name);
    console.error(error.stderr?.toString() || error.message);
    process.exit(1);
  }
}

console.log("\n🎉 ALL FUNCTIONS SUCCESSFULLY PASSED ROBUSTNESS VERIFICATION!");

