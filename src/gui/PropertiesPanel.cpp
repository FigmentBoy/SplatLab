#include "gui/PropertiesPanel.hpp"

#include "render/SplatRenderer.hpp"

#include <imgui.h>

#include <algorithm>

std::unique_ptr<PropertiesPanel> PropertiesPanel::create(RenderSettings& settings, ChangedCallback onChanged) {
    std::unique_ptr<PropertiesPanel> panel(new PropertiesPanel());
    if (!panel->init(settings, std::move(onChanged))) return nullptr;
    return panel;
}

bool PropertiesPanel::init(RenderSettings& settings, ChangedCallback onChanged) {
    m_settings = &settings;
    m_initial = std::make_unique<RenderSettings>(settings);
    m_onChanged = std::move(onChanged);
    return static_cast<bool>(m_onChanged);
}

void PropertiesPanel::drawMenuItems() {
    ImGui::MenuItem("Properties", nullptr, &m_visible);
}

void PropertiesPanel::drawWindows() {
    if (!m_visible) return;
    ImGui::SetNextWindowPos(ImVec2(300, 30), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(320, 0), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Properties", &m_visible)) {
        ImGui::End();
        return;
    }

    RenderSettings& s = *m_settings;
    bool changed = false;
    ImGui::PushItemWidth(-130.0f);

    // --- spherical harmonics -------------------------------------------------
    ImGui::SeparatorText("Spherical harmonics");
    int maxDegree = m_sceneShDegree >= 0 ? m_sceneShDegree : 3;
    bool useAll = s.shDegree < 0;
    if (ImGui::Checkbox("Use all bands in scene", &useAll)) {
        s.shDegree = useAll ? -1 : maxDegree;
        changed = true;
    }
    ImGui::BeginDisabled(useAll);
    int degree = useAll ? maxDegree : std::min(s.shDegree, maxDegree);
    if (ImGui::SliderInt("SH degree", &degree, 0, maxDegree)) {
        s.shDegree = degree;
        changed = true;
    }
    ImGui::EndDisabled();
    if (m_sceneShDegree >= 0) {
        ImGui::TextDisabled("Scene stores degree %d (%d coefficients)", m_sceneShDegree,
                            (m_sceneShDegree + 1) * (m_sceneShDegree + 1));
    } else {
        ImGui::TextDisabled("No scene loaded");
    }
    ImGui::TextDisabled("0 = view-independent colour (DC term only)");

    // --- Gaussians --------------------------------------------------------------
    ImGui::SeparatorText("Gaussians");
    changed |= ImGui::SliderFloat("Scale modifier", &s.scaleModifier, 0.01f, 2.0f, "%.3f",
                                  ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic);
    ImGui::SetItemTooltip("Multiplies every Gaussian's scale (1 = as trained).\nCtrl+click to type a value.");
    changed |= ImGui::DragFloat("Near cull", &s.nearCull, 0.005f, 0.0f, 10.0f, "%.3f",
                                ImGuiSliderFlags_AlwaysClamp);
    ImGui::SetItemTooltip("Gaussians closer to the camera than this view-space depth are culled.");

    // --- image --------------------------------------------------------------------
    ImGui::SeparatorText("Image");
    changed |= ImGui::ColorEdit3("Background", &s.background.x);
    changed |= ImGui::Checkbox("Tight tile binning", &s.tightTiles);
    ImGui::SetItemTooltip("Optimization only: the image is identical either way.");

    ImGui::PopItemWidth();
    ImGui::Spacing();
    if (ImGui::Button("Reset to defaults")) {
        s = *m_initial;
        changed = true;
    }

    if (changed) m_onChanged();
    ImGui::End();
}
