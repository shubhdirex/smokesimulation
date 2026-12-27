#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kWindowWidth = 900;
constexpr int kWindowHeight = 900;

struct SimParams {
    float dt = 1.0f / 60.0f;
    float rho = 1.0f;
    int pressureIters = 80;
    float sorOmega = 1.80f;
    float vorticity = 6.0f;
    float densityDissipation = 0.996f;
    float velocityDissipation = 0.999f;
    float windSpeed = 1.8f;
    int brushRadius = 4;
    int viewMode = 2;          // 0=Pressure, 1=Divergence, 2=Smoke, 3=Vorticity
    bool running = true;
    bool emitterOn = true;
    bool showVelocity = false;
    bool showGrid = false;
    float smokeColor[3] = {0.86f, 0.92f, 0.99f};
};

int divUp(int n, int groupSize) {
    return (n + groupSize - 1) / groupSize;
}

void glfwErrorCallback(int errorCode, const char* description) {
    std::cerr << "[GLFW Error " << errorCode << "] " << description << '\n';
}

void framebufferSizeCallback(GLFWwindow*, int width, int height) {
    glViewport(0, 0, width, height);
}

void updateWindowTitle(GLFWwindow* window, int res, const SimParams& p) {
    std::string title = "Smoke GPU (" + std::to_string(res) + "x" +
                        std::to_string(res) + ") - ";
    if (p.viewMode == 0) title += "Pressure (1)";
    else if (p.viewMode == 1) title += "Divergence (2)";
    else if (p.viewMode == 2) title += "Smoke (3)";
    else title += "Vorticity (4)";
    title += p.running ? " [RUN]" : " [PAUSED]";
    glfwSetWindowTitle(window, title.c_str());
}

std::string loadTextFile(const char* path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << path << '\n';
        return {};
    }
    std::ostringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

GLuint compileShader(GLenum type, const char* source, const char* label) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint success = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        char log[2048];
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        std::cerr << "[Shader Compile Error: " << label << "]\n" << log << '\n';
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

GLuint createGraphicsProgram(const char* vertPath, const char* fragPath) {
    std::string vertSrc = loadTextFile(vertPath);
    std::string fragSrc = loadTextFile(fragPath);
    if (vertSrc.empty() || fragSrc.empty()) return 0;

    GLuint vert = compileShader(GL_VERTEX_SHADER, vertSrc.c_str(), vertPath);
    GLuint frag = compileShader(GL_FRAGMENT_SHADER, fragSrc.c_str(), fragPath);
    if (vert == 0 || frag == 0) {
        glDeleteShader(vert);
        glDeleteShader(frag);
        return 0;
    }

    GLuint program = glCreateProgram();
    glAttachShader(program, vert);
    glAttachShader(program, frag);
    glLinkProgram(program);

    GLint success = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (!success) {
        char log[2048];
        glGetProgramInfoLog(program, sizeof(log), nullptr, log);
        std::cerr << "[Program Link Error: " << vertPath << "]\n" << log << '\n';
        glDeleteProgram(program);
        program = 0;
    }
    glDeleteShader(vert);
    glDeleteShader(frag);
    return program;
}

GLuint createComputeProgram(const char* compPath) {
    std::string src = loadTextFile(compPath);
    if (src.empty()) return 0;

    GLuint cs = compileShader(GL_COMPUTE_SHADER, src.c_str(), compPath);
    if (cs == 0) return 0;

    GLuint program = glCreateProgram();
    glAttachShader(program, cs);
    glLinkProgram(program);

    GLint success = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (!success) {
        char log[2048];
        glGetProgramInfoLog(program, sizeof(log), nullptr, log);
        std::cerr << "[Compute Link Error: " << compPath << "]\n" << log << '\n';
        glDeleteProgram(program);
        program = 0;
    }
    glDeleteShader(cs);
    return program;
}

void bindSampler(GLuint prog, const char* name, GLint unit, GLuint tex) {
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(GL_TEXTURE_2D, tex);
    glUniform1i(glGetUniformLocation(prog, name), unit);
}

void allocateFloatTexture(GLuint tex, int w, int h, GLint filter, const float* data) {
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, w, h, 0, GL_RED, GL_FLOAT, data);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void allocateMaskTexture(GLuint tex, int w, int h, const std::uint8_t* data) {
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, w, h, 0, GL_RED, GL_UNSIGNED_BYTE, data);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void uploadFloatTexture(GLuint tex, int w, int h, const float* data) {
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RED, GL_FLOAT, data);
    glBindTexture(GL_TEXTURE_2D, 0);
}

float readMaxAbsTexture(GLuint tex, int w, int h, std::vector<float>& scratch) {
    scratch.resize(static_cast<std::size_t>(w) * h);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_FLOAT, scratch.data());
    glBindTexture(GL_TEXTURE_2D, 0);

    float maxVal = 0.0f;
    for (float v : scratch) {
        maxVal = std::max(maxVal, std::abs(v));
    }
    return maxVal;
}

struct ComputePrograms {
    GLuint clear = 0;
    GLuint enforceWalls = 0;
    GLuint advectVel = 0;
    GLuint advectScalar = 0;
    GLuint forces = 0;
    GLuint vorticityCurl = 0;
    GLuint vorticityApply = 0;
    GLuint divergence = 0;
    GLuint pressureRB = 0;
    GLuint subtractGrad = 0;

    bool loadAll() {
        clear          = createComputeProgram("shaders/compute/clear.comp");
        enforceWalls   = createComputeProgram("shaders/compute/enforce_walls.comp");
        advectVel      = createComputeProgram("shaders/compute/advect_vel.comp");
        advectScalar   = createComputeProgram("shaders/compute/advect_scalar.comp");
        forces         = createComputeProgram("shaders/compute/forces.comp");
        vorticityCurl  = createComputeProgram("shaders/compute/vorticity_curl.comp");
        vorticityApply = createComputeProgram("shaders/compute/vorticity_apply.comp");
        divergence     = createComputeProgram("shaders/compute/divergence.comp");
        pressureRB     = createComputeProgram("shaders/compute/pressure_rb.comp");
        subtractGrad   = createComputeProgram("shaders/compute/subtract_grad.comp");

        return clear && enforceWalls && advectVel && advectScalar && forces &&
               vorticityCurl && vorticityApply && divergence && pressureRB && subtractGrad;
    }

    void destroy() {
        glDeleteProgram(clear);
        glDeleteProgram(enforceWalls);
        glDeleteProgram(advectVel);
        glDeleteProgram(advectScalar);
        glDeleteProgram(forces);
        glDeleteProgram(vorticityCurl);
        glDeleteProgram(vorticityApply);
        glDeleteProgram(divergence);
        glDeleteProgram(pressureRB);
        glDeleteProgram(subtractGrad);
    }
};

struct GpuSimState {
    int width = 0;
    int height = 0;
    float dx = 0.0f;

    GLuint uA = 0, uB = 0;
    GLuint vA = 0, vB = 0;
    GLuint densityA = 0, densityB = 0;
    GLuint pressureTex = 0;
    GLuint divergenceTex = 0;
    GLuint curlTex = 0;
    GLuint solidTex = 0;
    GLuint lineVbo = 0;

    GLuint gpuQueries[2] = {0, 0};
    int queryIdx = 0;
    bool queryPrimed = false;

    std::vector<std::uint8_t> solid;
    std::vector<std::uint8_t> solidUpload;
    std::vector<float> readback;
    std::vector<float> cpuU;
    std::vector<float> cpuV;
    std::vector<float> lineVerts;

    void initHandles() {
        glGenTextures(1, &uA);
        glGenTextures(1, &uB);
        glGenTextures(1, &vA);
        glGenTextures(1, &vB);
        glGenTextures(1, &densityA);
        glGenTextures(1, &densityB);
        glGenTextures(1, &pressureTex);
        glGenTextures(1, &divergenceTex);
        glGenTextures(1, &curlTex);
        glGenTextures(1, &solidTex);
        glGenQueries(2, gpuQueries);
    }

    void destroyHandles() {
        glDeleteTextures(1, &uA);
        glDeleteTextures(1, &uB);
        glDeleteTextures(1, &vA);
        glDeleteTextures(1, &vB);
        glDeleteTextures(1, &densityA);
        glDeleteTextures(1, &densityB);
        glDeleteTextures(1, &pressureTex);
        glDeleteTextures(1, &divergenceTex);
        glDeleteTextures(1, &curlTex);
        glDeleteTextures(1, &solidTex);
        glDeleteQueries(2, gpuQueries);
    }

    void syncSolid() {
        for (std::size_t idx = 0; idx < solid.size(); ++idx) {
            solidUpload[idx] = solid[idx] ? 255 : 0;
        }
        glBindTexture(GL_TEXTURE_2D, solidTex);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height,
                        GL_RED, GL_UNSIGNED_BYTE, solidUpload.data());
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    void fillCircleObstacle() {
        std::fill(solid.begin(), solid.end(), 0);
        const float cx = width * 0.42f;
        const float cy = height * 0.50f;
        const float r  = width * 0.095f;
        for (int j = 0; j < height; ++j) {
            for (int i = 0; i < width; ++i) {
                float dxCell = (i + 0.5f) - cx;
                float dyCell = (j + 0.5f) - cy;
                if (dxCell * dxCell + dyCell * dyCell <= r * r) {
                    solid[i + j * width] = 1;
                }
            }
        }
        syncSolid();
    }

    void fillVerticalBarrier() {
        std::fill(solid.begin(), solid.end(), 0);
        const int wallX = static_cast<int>(width * 0.45f);
        const int y0 = static_cast<int>(height * 0.28f);
        const int y1 = static_cast<int>(height * 0.72f);
        const int thick = std::max(1, width / 48);
        for (int j = y0; j <= y1; ++j) {
            for (int i = wallX; i < wallX + thick && i < width; ++i) {
                solid[i + j * width] = 1;
            }
        }
        syncSolid();
    }

    void uploadWind(float speed) {
        std::vector<float> uData(static_cast<std::size_t>(width + 1) * height, speed);
        std::vector<float> vData(static_cast<std::size_t>(width) * (height + 1), 0.0f);
        std::vector<float> pData(static_cast<std::size_t>(width) * height, 0.0f);
        uploadFloatTexture(uA, width + 1, height, uData.data());
        uploadFloatTexture(vA, width, height + 1, vData.data());
        uploadFloatTexture(pressureTex, width, height, pData.data());
    }

    void uploadSwirl() {
        std::vector<float> uData(static_cast<std::size_t>(width + 1) * height, 0.0f);
        std::vector<float> vData(static_cast<std::size_t>(width) * (height + 1), 0.0f);
        std::vector<float> dData(static_cast<std::size_t>(width) * height, 0.0f);
        std::vector<float> pData(static_cast<std::size_t>(width) * height, 0.0f);

        for (int j = 0; j < height; ++j) {
            float y = (j + 0.5f) / static_cast<float>(height);
            for (int i = 0; i <= width; ++i) {
                uData[i + j * (width + 1)] = -(y - 0.5f) * 2.0f;
            }
        }
        for (int j = 0; j <= height; ++j) {
            for (int i = 0; i < width; ++i) {
                float x = (i + 0.5f) / static_cast<float>(width);
                vData[i + j * width] = (x - 0.5f) * 2.0f;
            }
        }
        const int bandHalf = std::max(2, height / 16);
        const int marginX = std::max(4, width / 6);
        for (int j = height / 2 - bandHalf; j <= height / 2 + bandHalf - 1; ++j) {
            for (int i = marginX; i < width - marginX; ++i) {
                dData[i + j * width] = 1.0f;
            }
        }

        uploadFloatTexture(uA, width + 1, height, uData.data());
        uploadFloatTexture(vA, width, height + 1, vData.data());
        uploadFloatTexture(densityA, width, height, dData.data());
        uploadFloatTexture(pressureTex, width, height, pData.data());
    }

    void uploadClear() {
        std::vector<float> uZero(static_cast<std::size_t>(width + 1) * height, 0.0f);
        std::vector<float> vZero(static_cast<std::size_t>(width) * (height + 1), 0.0f);
        std::vector<float> cZero(static_cast<std::size_t>(width) * height, 0.0f);
        uploadFloatTexture(uA, width + 1, height, uZero.data());
        uploadFloatTexture(uB, width + 1, height, uZero.data());
        uploadFloatTexture(vA, width, height + 1, vZero.data());
        uploadFloatTexture(vB, width, height + 1, vZero.data());
        uploadFloatTexture(densityA, width, height, cZero.data());
        uploadFloatTexture(densityB, width, height, cZero.data());
        uploadFloatTexture(pressureTex, width, height, cZero.data());
        uploadFloatTexture(divergenceTex, width, height, cZero.data());
        uploadFloatTexture(curlTex, width, height, cZero.data());
    }

    void resize(int res, float windSpeed) {
        width = res;
        height = res;
        dx = 1.0f / static_cast<float>(res);
        queryPrimed = false;

        const std::size_t cellCount = static_cast<std::size_t>(width) * height;
        const std::size_t uCount = static_cast<std::size_t>(width + 1) * height;
        const std::size_t vCount = static_cast<std::size_t>(width) * (height + 1);

        solid.assign(cellCount, 0);
        solidUpload.assign(cellCount, 0);
        std::vector<float> uZero(uCount, 0.0f);
        std::vector<float> vZero(vCount, 0.0f);
        std::vector<float> cZero(cellCount, 0.0f);

        allocateFloatTexture(uA, width + 1, height, GL_LINEAR, uZero.data());
        allocateFloatTexture(uB, width + 1, height, GL_LINEAR, uZero.data());
        allocateFloatTexture(vA, width, height + 1, GL_LINEAR, vZero.data());
        allocateFloatTexture(vB, width, height + 1, GL_LINEAR, vZero.data());
        allocateFloatTexture(densityA, width, height, GL_LINEAR, cZero.data());
        allocateFloatTexture(densityB, width, height, GL_LINEAR, cZero.data());
        allocateFloatTexture(pressureTex, width, height, GL_NEAREST, cZero.data());
        allocateFloatTexture(divergenceTex, width, height, GL_NEAREST, cZero.data());
        allocateFloatTexture(curlTex, width, height, GL_NEAREST, cZero.data());
        allocateMaskTexture(solidTex, width, height, solidUpload.data());

        // Line VBO sized for subsampled <= 32x32 arrows
        const std::size_t maxLineFloats = (33u * 32u + 32u * 33u) * 4u;
        lineVerts.clear();
        lineVerts.reserve(maxLineFloats);
        glBindBuffer(GL_ARRAY_BUFFER, lineVbo);
        glBufferData(GL_ARRAY_BUFFER,
                     static_cast<GLsizeiptr>(maxLineFloats * sizeof(float)),
                     nullptr, GL_DYNAMIC_DRAW);
        glBindBuffer(GL_ARRAY_BUFFER, 0);

        fillCircleObstacle();
        uploadWind(windSpeed);
    }

    GLsizei rebuildArrowsFromGpu(float scale) {
        const std::size_t uCount = static_cast<std::size_t>(width + 1) * height;
        const std::size_t vCount = static_cast<std::size_t>(width) * (height + 1);
        cpuU.resize(uCount);
        cpuV.resize(vCount);

        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glBindTexture(GL_TEXTURE_2D, uA);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_FLOAT, cpuU.data());
        glBindTexture(GL_TEXTURE_2D, vA);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_FLOAT, cpuV.data());
        glBindTexture(GL_TEXTURE_2D, 0);

        lineVerts.clear();
        const int stride = std::max(1, width / 32);
        const float w = static_cast<float>(width);
        const float h = static_cast<float>(height);

        for (int j = 0; j < height; j += stride) {
            for (int i = 0; i <= width; i += stride) {
                float uVal = cpuU[i + j * (width + 1)];
                if (std::abs(uVal) < 0.001f) continue;
                float px = (i / w) * 2.0f - 1.0f;
                float py = ((j + 0.5f) / h) * 2.0f - 1.0f;
                lineVerts.push_back(px);
                lineVerts.push_back(py);
                lineVerts.push_back(px + uVal * scale);
                lineVerts.push_back(py);
            }
        }
        GLsizei uVertCount = static_cast<GLsizei>(lineVerts.size() / 2);

        for (int j = 0; j <= height; j += stride) {
            for (int i = 0; i < width; i += stride) {
                float vVal = cpuV[i + j * width];
                if (std::abs(vVal) < 0.001f) continue;
                float px = ((i + 0.5f) / w) * 2.0f - 1.0f;
                float py = (j / h) * 2.0f - 1.0f;
                lineVerts.push_back(px);
                lineVerts.push_back(py);
                lineVerts.push_back(px);
                lineVerts.push_back(py + vVal * scale);
            }
        }
        return uVertCount;
    }
};

void dispatchEnforceWalls(const ComputePrograms& cp, const GpuSimState& sim) {
    glUseProgram(cp.enforceWalls);
    glBindImageTexture(0, sim.uA, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    glBindImageTexture(1, sim.vA, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    bindSampler(cp.enforceWalls, "uSolid", 0, sim.solidTex);
    glUniform2i(glGetUniformLocation(cp.enforceWalls, "uSize"), sim.width, sim.height);
    glDispatchCompute(divUp(sim.width + 1, 16), divUp(sim.height + 1, 16), 1);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
}

void dispatchDivergence(const ComputePrograms& cp, const GpuSimState& sim) {
    glUseProgram(cp.divergence);
    glBindImageTexture(0, sim.divergenceTex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    bindSampler(cp.divergence, "uVelU", 0, sim.uA);
    bindSampler(cp.divergence, "uVelV", 1, sim.vA);
    bindSampler(cp.divergence, "uSolid", 2, sim.solidTex);
    glUniform2i(glGetUniformLocation(cp.divergence, "uSize"), sim.width, sim.height);
    glUniform1f(glGetUniformLocation(cp.divergence, "uDx"), sim.dx);
    glDispatchCompute(divUp(sim.width, 16), divUp(sim.height, 16), 1);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
}

void dispatchVorticityCurl(const ComputePrograms& cp, const GpuSimState& sim) {
    glUseProgram(cp.vorticityCurl);
    glBindImageTexture(0, sim.curlTex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    bindSampler(cp.vorticityCurl, "uVelU", 0, sim.uA);
    bindSampler(cp.vorticityCurl, "uVelV", 1, sim.vA);
    bindSampler(cp.vorticityCurl, "uSolid", 2, sim.solidTex);
    glUniform2i(glGetUniformLocation(cp.vorticityCurl, "uSize"), sim.width, sim.height);
    glUniform1f(glGetUniformLocation(cp.vorticityCurl, "uDx"), sim.dx);
    glDispatchCompute(divUp(sim.width, 16), divUp(sim.height, 16), 1);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
}

void dispatchForces(const ComputePrograms& cp, const GpuSimState& sim,
                    const SimParams& p, int mode,
                    bool mouseActive, int mouseCI, int mouseCJ, float mvx, float mvy) {
    const int nozzleX = std::max(2, sim.width / 16);
    const int halfH   = std::max(2, sim.height / 14);

    glUseProgram(cp.forces);
    glBindImageTexture(0, sim.uA, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32F);
    glBindImageTexture(1, sim.vA, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32F);
    glBindImageTexture(2, sim.densityA, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32F);
    bindSampler(cp.forces, "uSolid", 0, sim.solidTex);
    glUniform2i(glGetUniformLocation(cp.forces, "uSize"), sim.width, sim.height);
    glUniform1i(glGetUniformLocation(cp.forces, "uApplyMode"), mode);
    glUniform1i(glGetUniformLocation(cp.forces, "uEmitterOn"), p.emitterOn ? 1 : 0);
    glUniform1f(glGetUniformLocation(cp.forces, "uWindSpeed"), p.windSpeed);
    glUniform1i(glGetUniformLocation(cp.forces, "uNozzleX"), nozzleX);
    glUniform1i(glGetUniformLocation(cp.forces, "uNozzleHalfH"), halfH);
    glUniform1i(glGetUniformLocation(cp.forces, "uMouseActive"), mouseActive ? 1 : 0);
    glUniform2i(glGetUniformLocation(cp.forces, "uMouseCell"), mouseCI, mouseCJ);
    glUniform2f(glGetUniformLocation(cp.forces, "uMouseVel"), mvx, mvy);
    glUniform1i(glGetUniformLocation(cp.forces, "uBrushRadius"), p.brushRadius);
    glDispatchCompute(divUp(sim.width + 1, 16), divUp(sim.height + 1, 16), 1);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
}

}  // namespace

int main() {
    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW.\n";
        return -1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(kWindowWidth, kWindowHeight,
                                          "Smoke GPU", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create GLFW window.\n";
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    glfwSetFramebufferSizeCallback(window, framebufferSizeCallback);

    int gladVersion = gladLoadGL(reinterpret_cast<GLADloadfunc>(glfwGetProcAddress));
    if (gladVersion == 0) {
        std::cerr << "Failed to initialize GLAD.\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        return -1;
    }

    int fbWidth = 0, fbHeight = 0;
    glfwGetFramebufferSize(window, &fbWidth, &fbHeight);
    glViewport(0, 0, fbWidth, fbHeight);

    const GLubyte* glVersion = glGetString(GL_VERSION);
    const GLubyte* glRenderer = glGetString(GL_RENDERER);
    std::cout << "OpenGL Version: "
              << (glVersion ? reinterpret_cast<const char*>(glVersion) : "Unknown") << '\n';
    std::cout << "GPU Renderer: "
              << (glRenderer ? reinterpret_cast<const char*>(glRenderer) : "Unknown") << '\n';

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 430");

    GLuint shaderProgram = createGraphicsProgram("shaders/grid.vert", "shaders/grid.frag");
    GLuint lineProgram = createGraphicsProgram("shaders/line.vert", "shaders/line.frag");
    ComputePrograms cp;
    if (!shaderProgram || !lineProgram || !cp.loadAll()) {
        cp.destroy();
        glDeleteProgram(shaderProgram);
        glDeleteProgram(lineProgram);
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        glfwDestroyWindow(window);
        glfwTerminate();
        return -1;
    }

    const float quadVertices[] = {
        -1.0f, -1.0f,  0.0f, 0.0f,
         1.0f, -1.0f,  1.0f, 0.0f,
         1.0f,  1.0f,  1.0f, 1.0f,
        -1.0f, -1.0f,  0.0f, 0.0f,
         1.0f,  1.0f,  1.0f, 1.0f,
        -1.0f,  1.0f,  0.0f, 1.0f
    };

    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quadVertices), quadVertices, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), nullptr);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float),
                          reinterpret_cast<void*>(2 * sizeof(float)));
    glBindVertexArray(0);

    GLuint lineVao = 0, lineVbo = 0;
    glGenVertexArrays(1, &lineVao);
    glGenBuffers(1, &lineVbo);
    glBindVertexArray(lineVao);
    glBindBuffer(GL_ARRAY_BUFFER, lineVbo);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), nullptr);
    glBindVertexArray(0);

    SimParams params;
    int selectedResIdx = 1;  // 0=64, 1=128, 2=256, 3=512
    constexpr int kResolutions[] = {64, 128, 256, 512};
    const char* kResLabels[] = {"64 x 64", "128 x 128", "256 x 256", "512 x 512"};

    GpuSimState sim;
    sim.lineVbo = lineVbo;
    sim.initHandles();
    sim.resize(kResolutions[selectedResIdx], params.windSpeed);

    GLint fieldLoc      = glGetUniformLocation(shaderProgram, "uField");
    GLint solidLoc      = glGetUniformLocation(shaderProgram, "uSolid");
    GLint maxValLoc     = glGetUniformLocation(shaderProgram, "uMaxVal");
    GLint gridSizeLoc   = glGetUniformLocation(shaderProgram, "uGridSize");
    GLint viewModeLoc   = glGetUniformLocation(shaderProgram, "uViewMode");
    GLint gridAlphaLoc  = glGetUniformLocation(shaderProgram, "uGridAlpha");
    GLint smokeColorLoc = glGetUniformLocation(shaderProgram, "uSmokeColor");
    GLint lineColorLoc  = glGetUniformLocation(lineProgram, "uColor");

    GLint rbColorLoc = glGetUniformLocation(cp.pressureRB, "uColor");

    bool prevVDown = false, prevPDown = false, prevEDown = false;
    bool prevGDown = false, prevSpaceDown = false, wasLeftDown = false;
    double prevMouseX = 0.0, prevMouseY = 0.0;

    float gpuSimMs = 0.0f;
    float lastDivBefore = 0.0f, lastDivAfter = 0.0f;
    bool measureDivOnce = false;
    bool vsync = true;

    updateWindowTitle(window, sim.width, params);

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        if (!io.WantCaptureKeyboard) {
            if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
                glfwSetWindowShouldClose(window, GLFW_TRUE);
            if (glfwGetKey(window, GLFW_KEY_1) == GLFW_PRESS && params.viewMode != 0) {
                params.viewMode = 0;
                updateWindowTitle(window, sim.width, params);
            }
            if (glfwGetKey(window, GLFW_KEY_2) == GLFW_PRESS && params.viewMode != 1) {
                params.viewMode = 1;
                updateWindowTitle(window, sim.width, params);
            }
            if (glfwGetKey(window, GLFW_KEY_3) == GLFW_PRESS && params.viewMode != 2) {
                params.viewMode = 2;
                updateWindowTitle(window, sim.width, params);
            }
            if (glfwGetKey(window, GLFW_KEY_4) == GLFW_PRESS && params.viewMode != 3) {
                params.viewMode = 3;
                updateWindowTitle(window, sim.width, params);
            }

            bool vDown = (glfwGetKey(window, GLFW_KEY_V) == GLFW_PRESS);
            if (vDown && !prevVDown) params.showVelocity = !params.showVelocity;
            prevVDown = vDown;

            bool gDown = (glfwGetKey(window, GLFW_KEY_G) == GLFW_PRESS);
            if (gDown && !prevGDown) params.showGrid = !params.showGrid;
            prevGDown = gDown;

            bool pDown = (glfwGetKey(window, GLFW_KEY_P) == GLFW_PRESS);
            if (pDown && !prevPDown) {
                params.running = !params.running;
                updateWindowTitle(window, sim.width, params);
            }
            prevPDown = pDown;

            bool eDown = (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS);
            if (eDown && !prevEDown) params.emitterOn = !params.emitterOn;
            prevEDown = eDown;

            if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) sim.uploadWind(params.windSpeed);
            if (glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS) sim.uploadSwirl();
            if (glfwGetKey(window, GLFW_KEY_C) == GLFW_PRESS) sim.uploadClear();
            if (glfwGetKey(window, GLFW_KEY_O) == GLFW_PRESS) sim.fillCircleObstacle();
            if (glfwGetKey(window, GLFW_KEY_X) == GLFW_PRESS) {
                std::fill(sim.solid.begin(), sim.solid.end(), 0);
                sim.syncSolid();
            }
        }

        bool spaceDown = (!io.WantCaptureKeyboard &&
                          glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS);
        bool singleStep = (spaceDown && !prevSpaceDown);
        prevSpaceDown = spaceDown;

        // Dear ImGui panel
        ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(285, 0), ImGuiCond_FirstUseEver);
        ImGui::Begin("GPU Fluid Controls");

        ImGui::Text("FPS: %.1f (GPU Sim: %.2f ms)", io.Framerate, gpuSimMs);
        ImGui::Text("Last |div|: %.3f -> %.3f", lastDivBefore, lastDivAfter);
        if (ImGui::Button("Measure |div|")) measureDivOnce = true;
        ImGui::SameLine();
        if (ImGui::Checkbox("VSync", &vsync)) glfwSwapInterval(vsync ? 1 : 0);
        ImGui::Separator();

        if (ImGui::Combo("Grid Res", &selectedResIdx, kResLabels, 4)) {
            int newRes = kResolutions[selectedResIdx];
            params.brushRadius = std::max(2, newRes / 32);
            sim.resize(newRes, params.windSpeed);
            updateWindowTitle(window, newRes, params);
        }

        if (ImGui::Button(params.running ? "Pause [P]" : "Play [P]")) {
            params.running = !params.running;
            updateWindowTitle(window, sim.width, params);
        }
        ImGui::SameLine();
        if (ImGui::Button("Step [Space]")) singleStep = true;
        ImGui::SameLine();
        if (ImGui::Button("Clear [C]")) sim.uploadClear();

        ImGui::Separator();
        if (ImGui::RadioButton("Smoke [3]", &params.viewMode, 2))
            updateWindowTitle(window, sim.width, params);
        ImGui::SameLine();
        if (ImGui::RadioButton("Pressure [1]", &params.viewMode, 0))
            updateWindowTitle(window, sim.width, params);
        if (ImGui::RadioButton("Div [2]", &params.viewMode, 1))
            updateWindowTitle(window, sim.width, params);
        ImGui::SameLine();
        if (ImGui::RadioButton("Vorticity [4]", &params.viewMode, 3))
            updateWindowTitle(window, sim.width, params);

        ImGui::Checkbox("Emitter [E]", &params.emitterOn);
        ImGui::SameLine();
        ImGui::Checkbox("Arrows [V]", &params.showVelocity);
        ImGui::SameLine();
        ImGui::Checkbox("Grid [G]", &params.showGrid);
        ImGui::ColorEdit3("Smoke Tint", params.smokeColor);

        ImGui::Separator();
        ImGui::SliderFloat("dt", &params.dt, 0.004f, 0.033f, "%.4f");
        ImGui::SliderInt("RB Iterations", &params.pressureIters, 10, 300);
        ImGui::SliderFloat("SOR Omega", &params.sorOmega, 1.0f, 1.95f, "%.2f");
        ImGui::SliderFloat("Vorticity", &params.vorticity, 0.0f, 25.0f, "%.2f");
        ImGui::SliderFloat("Smoke Diss", &params.densityDissipation, 0.96f, 1.0f, "%.4f");
        ImGui::SliderFloat("Vel Diss", &params.velocityDissipation, 0.98f, 1.0f, "%.4f");
        ImGui::SliderFloat("Wind Speed", &params.windSpeed, 0.0f, 4.0f, "%.2f");
        ImGui::SliderInt("Brush Rad", &params.brushRadius, 1, 16);

        ImGui::Separator();
        if (ImGui::Button("Pillar [O]")) sim.fillCircleObstacle();
        ImGui::SameLine();
        if (ImGui::Button("Wall")) sim.fillVerticalBarrier();
        ImGui::SameLine();
        if (ImGui::Button("No Solids [X]")) {
            std::fill(sim.solid.begin(), sim.solid.end(), 0);
            sim.syncSolid();
        }
        if (ImGui::Button("Wind [W]")) sim.uploadWind(params.windSpeed);
        ImGui::SameLine();
        if (ImGui::Button("Swirl Ring [R]")) sim.uploadSwirl();

        ImGui::TextDisabled("Left-Drag: Push+Smoke | Right-Drag: Solid (+Shift Erase)");
        ImGui::End();

        // Capture mouse interaction params for the GPU forces shader
        double mouseX = 0.0, mouseY = 0.0;
        glfwGetCursorPos(window, &mouseX, &mouseY);
        int winW = 0, winH = 0;
        glfwGetWindowSize(window, &winW, &winH);

        bool mouseActive = false;
        int mouseCI = 0, mouseCJ = 0;
        float mvx = 0.0f, mvy = 0.0f;

        bool leftDown = (!io.WantCaptureMouse &&
                         glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
        if (leftDown && wasLeftDown && winW > 0 && winH > 0) {
            float uCoord = static_cast<float>(mouseX) / static_cast<float>(winW);
            float vCoord = 1.0f - static_cast<float>(mouseY) / static_cast<float>(winH);
            mouseCI = std::clamp(static_cast<int>(uCoord * sim.width), 0, sim.width - 1);
            mouseCJ = std::clamp(static_cast<int>(vCoord * sim.height), 0, sim.height - 1);
            mvx = static_cast<float>(mouseX - prevMouseX) * 0.08f;
            mvy = static_cast<float>(-(mouseY - prevMouseY)) * 0.08f;
            mouseActive = true;
        }
        wasLeftDown = leftDown;
        prevMouseX = mouseX;
        prevMouseY = mouseY;

        bool rightDown = (!io.WantCaptureMouse &&
                          glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS);
        if (rightDown && winW > 0 && winH > 0) {
            float uCoord = static_cast<float>(mouseX) / static_cast<float>(winW);
            float vCoord = 1.0f - static_cast<float>(mouseY) / static_cast<float>(winH);
            int ci = std::clamp(static_cast<int>(uCoord * sim.width), 0, sim.width - 1);
            int cj = std::clamp(static_cast<int>(vCoord * sim.height), 0, sim.height - 1);

            bool erase = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                          glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);
            const int r = params.brushRadius;
            for (int dj = -r; dj <= r; ++dj) {
                for (int di = -r; di <= r; ++di) {
                    if (di * di + dj * dj > r * r) continue;
                    int ni = ci + di, nj = cj + dj;
                    if (ni < 0 || ni >= sim.width || nj < 0 || nj >= sim.height) continue;
                    sim.solid[ni + nj * sim.width] = erase ? 0 : 1;
                }
            }
            sim.syncSolid();
        }

        // === GPU Compute Pipeline ===
        bool doMeasure = singleStep || measureDivOnce;
        measureDivOnce = false;

        if (params.running || singleStep) {
            if (sim.queryPrimed) {
                GLint available = 0;
                glGetQueryObjectiv(sim.gpuQueries[1 - sim.queryIdx],
                                   GL_QUERY_RESULT_AVAILABLE, &available);
                if (available) {
                    GLuint64 elapsedNs = 0;
                    glGetQueryObjectui64v(sim.gpuQueries[1 - sim.queryIdx],
                                          GL_QUERY_RESULT, &elapsedNs);
                    gpuSimMs = static_cast<float>(elapsedNs) * 1e-6f;
                }
            }

            glBeginQuery(GL_TIME_ELAPSED, sim.gpuQueries[sim.queryIdx]);

            // 1. Seal walls & self-advect velocity (ping-pong uA/vA -> uB/vB)
            dispatchEnforceWalls(cp, sim);

            glUseProgram(cp.advectVel);
            glBindImageTexture(0, sim.uB, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
            glBindImageTexture(1, sim.vB, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
            bindSampler(cp.advectVel, "uVelUSrc", 0, sim.uA);
            bindSampler(cp.advectVel, "uVelVSrc", 1, sim.vA);
            bindSampler(cp.advectVel, "uSolid", 2, sim.solidTex);
            glUniform2i(glGetUniformLocation(cp.advectVel, "uSize"), sim.width, sim.height);
            glUniform1f(glGetUniformLocation(cp.advectVel, "uDx"), sim.dx);
            glUniform1f(glGetUniformLocation(cp.advectVel, "uDt"), params.dt);
            glUniform1f(glGetUniformLocation(cp.advectVel, "uDissipation"),
                        params.velocityDissipation);
            glDispatchCompute(divUp(sim.width + 1, 16), divUp(sim.height + 1, 16), 1);
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
            std::swap(sim.uA, sim.uB);
            std::swap(sim.vA, sim.vB);

            // 2. Nozzle + mouse velocity + vorticity confinement (gather)
            dispatchForces(cp, sim, params, 0, mouseActive, mouseCI, mouseCJ, mvx, mvy);
            if (params.vorticity > 0.0f) {
                dispatchVorticityCurl(cp, sim);
                glUseProgram(cp.vorticityApply);
                glBindImageTexture(0, sim.uA, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32F);
                glBindImageTexture(1, sim.vA, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32F);
                bindSampler(cp.vorticityApply, "uCurl", 0, sim.curlTex);
                bindSampler(cp.vorticityApply, "uSolid", 1, sim.solidTex);
                glUniform2i(glGetUniformLocation(cp.vorticityApply, "uSize"),
                            sim.width, sim.height);
                glUniform1f(glGetUniformLocation(cp.vorticityApply, "uDx"), sim.dx);
                glUniform1f(glGetUniformLocation(cp.vorticityApply, "uDt"), params.dt);
                glUniform1f(glGetUniformLocation(cp.vorticityApply, "uEpsilon"),
                            params.vorticity);
                glDispatchCompute(divUp(sim.width + 1, 16), divUp(sim.height + 1, 16), 1);
                glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
            }

            // 3. Enforce walls, compute divergence, clear pressure, Red-Black SOR, project
            dispatchEnforceWalls(cp, sim);
            dispatchDivergence(cp, sim);

            if (doMeasure) {
                glEndQuery(GL_TIME_ELAPSED);
                lastDivBefore = readMaxAbsTexture(sim.divergenceTex, sim.width, sim.height,
                                                  sim.readback);
                glBeginQuery(GL_TIME_ELAPSED, sim.gpuQueries[sim.queryIdx]);
            }

            glUseProgram(cp.clear);
            glBindImageTexture(0, sim.pressureTex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
            glUniform2i(glGetUniformLocation(cp.clear, "uSize"), sim.width, sim.height);
            glDispatchCompute(divUp(sim.width, 16), divUp(sim.height, 16), 1);
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

            glUseProgram(cp.pressureRB);
            glBindImageTexture(0, sim.pressureTex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32F);
            bindSampler(cp.pressureRB, "uDivergence", 0, sim.divergenceTex);
            bindSampler(cp.pressureRB, "uSolid", 1, sim.solidTex);
            glUniform2i(glGetUniformLocation(cp.pressureRB, "uSize"), sim.width, sim.height);
            glUniform1f(glGetUniformLocation(cp.pressureRB, "uScale"),
                        (params.rho * sim.dx * sim.dx) / params.dt);
            glUniform1f(glGetUniformLocation(cp.pressureRB, "uOmega"), params.sorOmega);

            const int gx = divUp(sim.width, 16);
            const int gy = divUp(sim.height, 16);
            for (int iter = 0; iter < params.pressureIters; ++iter) {
                glUniform1i(rbColorLoc, 0);  // Red pass
                glDispatchCompute(gx, gy, 1);
                glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

                glUniform1i(rbColorLoc, 1);  // Black pass
                glDispatchCompute(gx, gy, 1);
                glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            }
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

            glUseProgram(cp.subtractGrad);
            glBindImageTexture(0, sim.uA, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32F);
            glBindImageTexture(1, sim.vA, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32F);
            bindSampler(cp.subtractGrad, "uPressure", 0, sim.pressureTex);
            bindSampler(cp.subtractGrad, "uSolid", 1, sim.solidTex);
            glUniform2i(glGetUniformLocation(cp.subtractGrad, "uSize"), sim.width, sim.height);
            glUniform1f(glGetUniformLocation(cp.subtractGrad, "uScale"),
                        params.dt / (params.rho * sim.dx));
            glDispatchCompute(divUp(sim.width + 1, 16), divUp(sim.height + 1, 16), 1);
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

            // Refresh divergence if viewing [2] or measuring
            if (params.viewMode == 1 || doMeasure) {
                dispatchDivergence(cp, sim);
            }

            // 4. Stamp smoke & advect along the divergence-free velocity (ping-pong densityA/B)
            dispatchForces(cp, sim, params, 1, mouseActive, mouseCI, mouseCJ, mvx, mvy);

            glUseProgram(cp.advectScalar);
            glBindImageTexture(0, sim.densityB, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
            bindSampler(cp.advectScalar, "uFieldSrc", 0, sim.densityA);
            bindSampler(cp.advectScalar, "uVelU", 1, sim.uA);
            bindSampler(cp.advectScalar, "uVelV", 2, sim.vA);
            bindSampler(cp.advectScalar, "uSolid", 3, sim.solidTex);
            glUniform2i(glGetUniformLocation(cp.advectScalar, "uSize"), sim.width, sim.height);
            glUniform1f(glGetUniformLocation(cp.advectScalar, "uDx"), sim.dx);
            glUniform1f(glGetUniformLocation(cp.advectScalar, "uDt"), params.dt);
            glUniform1f(glGetUniformLocation(cp.advectScalar, "uDissipation"),
                        params.densityDissipation);
            glDispatchCompute(gx, gy, 1);
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
            std::swap(sim.densityA, sim.densityB);

            if (params.viewMode == 3) {
                dispatchVorticityCurl(cp, sim);
            }

            glEndQuery(GL_TIME_ELAPSED);
            sim.queryIdx = 1 - sim.queryIdx;
            sim.queryPrimed = true;

            if (doMeasure) {
                lastDivAfter = readMaxAbsTexture(sim.divergenceTex, sim.width, sim.height,
                                                 sim.readback);
            }
        }

        // Render straight from GPU textures — zero per-frame CPU uploads!
        GLuint activeTex = (params.viewMode == 0) ? sim.pressureTex
                         : (params.viewMode == 1) ? sim.divergenceTex
                         : (params.viewMode == 2) ? sim.densityA
                                                  : sim.curlTex;
        float activeMaxVal = (params.viewMode == 0) ? 0.5f
                           : (params.viewMode == 1) ? (0.35f * sim.width)
                           : (params.viewMode == 2) ? 1.0f
                                                    : (0.7f * sim.width);
        float gridAlpha = params.showGrid ? (params.viewMode == 2 ? 0.16f : 0.45f) : 0.0f;

        glClearColor(0.03f, 0.04f, 0.06f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        glUseProgram(shaderProgram);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, activeTex);
        glUniform1i(fieldLoc, 0);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, sim.solidTex);
        glUniform1i(solidLoc, 1);
        glUniform1f(maxValLoc, activeMaxVal);
        glUniform2f(gridSizeLoc,
                    static_cast<float>(sim.width), static_cast<float>(sim.height));
        glUniform1i(viewModeLoc, params.viewMode);
        glUniform1f(gridAlphaLoc, gridAlpha);
        glUniform3f(smokeColorLoc,
                    params.smokeColor[0], params.smokeColor[1], params.smokeColor[2]);
        glBindVertexArray(vao);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        if (params.showVelocity) {
            constexpr float kVelocityScale = 0.045f;
            GLsizei uVertCount = sim.rebuildArrowsFromGpu(kVelocityScale);
            GLsizei totalVertCount = static_cast<GLsizei>(sim.lineVerts.size() / 2);
            GLsizei vVertCount = totalVertCount - uVertCount;

            if (!sim.lineVerts.empty()) {
                glBindBuffer(GL_ARRAY_BUFFER, sim.lineVbo);
                glBufferSubData(GL_ARRAY_BUFFER, 0,
                                static_cast<GLsizeiptr>(sim.lineVerts.size() * sizeof(float)),
                                sim.lineVerts.data());

                glUseProgram(lineProgram);
                glBindVertexArray(lineVao);
                glUniform3f(lineColorLoc, 1.0f, 0.65f, 0.10f);
                if (uVertCount > 0) glDrawArrays(GL_LINES, 0, uVertCount);
                glUniform3f(lineColorLoc, 1.0f, 0.25f, 0.80f);
                if (vVertCount > 0) glDrawArrays(GL_LINES, uVertCount, vVertCount);
            }
        }

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    sim.destroyHandles();
    cp.destroy();
    glDeleteVertexArrays(1, &lineVao);
    glDeleteBuffers(1, &lineVbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(lineProgram);
    glDeleteProgram(shaderProgram);

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}