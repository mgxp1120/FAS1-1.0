#pragma once
// Cursor alinhado: o cursor real fica preso na janela do jogo (os cliques vao para
// o lugar certo), ele e escondido e uma copia ampliada e desenhada sobre a imagem.
#include "Common.h"
#include <d3d11.h>
#include <d3dcompiler.h>
#include <magnification.h>
#include <winrt/base.h>
#include <algorithm>
#include <cstring>
#include <vector>

namespace ars1 {

class CursorOverlay {
public:
    ~CursorOverlay() { Release(); if (m_mag) ::MagUninitialize(); }

    bool Initialize(ID3D11Device* device) {
        m_device = device;
        m_mag = ::MagInitialize() != FALSE;
        if (!m_mag) return false;

        static const char* kHlsl =
            "Texture2D t:register(t0); SamplerState s:register(s0);"
            "struct V{float4 p:SV_POSITION; float2 uv:TEXCOORD0;};"
            "V VS(uint i:SV_VertexID){V o; o.uv=float2((i<<1)&2,i&2);"
            "o.p=float4(o.uv*float2(2,-2)+float2(-1,1),0,1); return o;}"
            "float4 PS(V i):SV_TARGET{ if(any(i.uv>1)) discard; return t.Sample(s,i.uv);}";

        winrt::com_ptr<ID3DBlob> vs, ps;
        if (FAILED(::D3DCompile(kHlsl, std::strlen(kHlsl), nullptr, nullptr, nullptr, "VS", "vs_5_0", 0, 0, vs.put(), nullptr)) ||
            FAILED(::D3DCompile(kHlsl, std::strlen(kHlsl), nullptr, nullptr, nullptr, "PS", "ps_5_0", 0, 0, ps.put(), nullptr))) {
            return false;
        }
        D3D11_BLEND_DESC bd{};
        auto& rt = bd.RenderTarget[0];
        rt.BlendEnable = TRUE;
        rt.SrcBlend = D3D11_BLEND_ONE;               // alpha pre-multiplicado
        rt.DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
        rt.BlendOp = D3D11_BLEND_OP_ADD;
        rt.SrcBlendAlpha = D3D11_BLEND_ONE;
        rt.DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
        rt.BlendOpAlpha = D3D11_BLEND_OP_ADD;
        rt.RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
        return SUCCEEDED(device->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr, m_vs.put())) &&
               SUCCEEDED(device->CreatePixelShader(ps->GetBufferPointer(), ps->GetBufferSize(), nullptr, m_ps.put())) &&
               SUCCEEDED(device->CreateBlendState(&bd, m_blend.put()));
    }

    // Chamar a cada volta do loop. Retorna true se o cursor mudou (precisa redesenhar).
    bool Update(HWND target) {
        RECT rc{};
        POINT origin{};
        CURSORINFO ci{ sizeof(ci) };
        if (!m_mag || !::GetClientRect(target, &rc) || !::ClientToScreen(target, &origin) ||
            !::GetCursorInfo(&ci)) {
            return false;
        }
        ::OffsetRect(&rc, origin.x, origin.y);
        m_client = rc;

        const bool visible = (ci.flags & CURSOR_SHOWING) != 0;
        // So prende quando o jogo mostra o cursor; em camera FPS o proprio jogo controla.
        if (visible) ::ClipCursor(&rc);
        if (!m_hidden) m_hidden = ::MagShowSystemCursor(FALSE) != FALSE;

        const bool changed = visible != m_visible || ci.hCursor != m_cursor ||
            ci.ptScreenPos.x != m_pos.x || ci.ptScreenPos.y != m_pos.y;
        if (ci.hCursor != m_cursor) LoadShape(ci.hCursor);
        m_cursor = ci.hCursor;
        m_pos = ci.ptScreenPos;
        m_visible = visible;
        return changed;
    }

    void Draw(ID3D11DeviceContext* ctx, ID3D11RenderTargetView* rtv,
              ID3D11SamplerState* sampler, const ViewportRect& dst) {
        const float cw = static_cast<float>(m_client.right - m_client.left);
        const float ch = static_cast<float>(m_client.bottom - m_client.top);
        if (!m_hidden || !m_visible || !m_srv || cw <= 0 || ch <= 0) return;

        const float sx = dst.width / cw, sy = dst.height / ch;
        D3D11_VIEWPORT vp{};
        vp.TopLeftX = dst.x + (m_pos.x - m_client.left - m_hotX) * sx;
        vp.TopLeftY = dst.y + (m_pos.y - m_client.top - m_hotY) * sy;
        vp.Width = m_w * sx;
        vp.Height = m_h * sy;
        vp.MaxDepth = 1.0f;

        ID3D11ShaderResourceView* srv = m_srv.get();
        ctx->OMSetRenderTargets(1, &rtv, nullptr);
        ctx->OMSetBlendState(m_blend.get(), nullptr, 0xFFFFFFFF);
        ctx->RSSetViewports(1, &vp);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(m_vs.get(), nullptr, 0);
        ctx->PSSetShader(m_ps.get(), nullptr, 0);
        ctx->PSSetShaderResources(0, 1, &srv);
        ctx->PSSetSamplers(0, 1, &sampler);
        ctx->Draw(3, 0);
        srv = nullptr;
        ctx->PSSetShaderResources(0, 1, &srv);
        ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
    }

    // Devolve o mouse ao normal (Alt+Tab, saida).
    void Release() {
        if (m_hidden) {
            ::ClipCursor(nullptr);
            ::MagShowSystemCursor(TRUE);
            m_hidden = false;
        }
    }

private:
    // Desenha o cursor sobre preto e sobre branco para descobrir a transparencia.
    void LoadShape(HCURSOR cursor) {
        m_srv = nullptr;
        ICONINFO ii{};
        if (!cursor || !::GetIconInfo(cursor, &ii)) return;
        BITMAP bm{};
        ::GetObjectW(ii.hbmColor ? ii.hbmColor : ii.hbmMask, sizeof(bm), &bm);
        m_w = bm.bmWidth;
        m_h = ii.hbmColor ? bm.bmHeight : bm.bmHeight / 2;
        m_hotX = static_cast<int>(ii.xHotspot);
        m_hotY = static_cast<int>(ii.yHotspot);
        if (ii.hbmColor) ::DeleteObject(ii.hbmColor);
        if (ii.hbmMask) ::DeleteObject(ii.hbmMask);
        if (m_w <= 0 || m_h <= 0) return;

        BITMAPINFO bi{};
        bi.bmiHeader = { sizeof(BITMAPINFOHEADER), m_w, -m_h, 1, 32, BI_RGB };
        void* bits = nullptr;
        HDC dc = ::CreateCompatibleDC(nullptr);
        HBITMAP dib = ::CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
        if (dib) {
            HGDIOBJ old = ::SelectObject(dc, dib);
            const size_t n = static_cast<size_t>(m_w) * m_h;
            auto render = [&](int fill) {
                std::memset(bits, fill, n * 4);
                ::DrawIconEx(dc, 0, 0, cursor, m_w, m_h, 0, nullptr, DI_NORMAL);
                ::GdiFlush();
                auto* p = static_cast<uint32_t*>(bits);
                return std::vector<uint32_t>(p, p + n);
            };
            const auto black = render(0x00);
            const auto white = render(0xFF);
            std::vector<uint32_t> out(n);
            for (size_t i = 0; i < n; ++i) {
                const int diff = static_cast<int>(white[i] & 0xFF) - static_cast<int>(black[i] & 0xFF);
                const uint32_t a = static_cast<uint32_t>(std::clamp(255 - diff, 0, 255));
                out[i] = (black[i] & 0x00FFFFFF) | (a << 24);
            }
            D3D11_TEXTURE2D_DESC td{};
            td.Width = m_w;
            td.Height = m_h;
            td.MipLevels = td.ArraySize = 1;
            td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            D3D11_SUBRESOURCE_DATA sd{ out.data(), static_cast<UINT>(m_w * 4), 0 };
            winrt::com_ptr<ID3D11Texture2D> tex;
            if (SUCCEEDED(m_device->CreateTexture2D(&td, &sd, tex.put()))) {
                m_device->CreateShaderResourceView(tex.get(), nullptr, m_srv.put());
            }
            ::SelectObject(dc, old);
            ::DeleteObject(dib);
        }
        ::DeleteDC(dc);
    }

    ID3D11Device* m_device = nullptr;
    winrt::com_ptr<ID3D11VertexShader> m_vs;
    winrt::com_ptr<ID3D11PixelShader> m_ps;
    winrt::com_ptr<ID3D11BlendState> m_blend;
    winrt::com_ptr<ID3D11ShaderResourceView> m_srv;
    HCURSOR m_cursor = nullptr;
    POINT m_pos{};
    RECT m_client{};
    int m_w = 0, m_h = 0, m_hotX = 0, m_hotY = 0;
    bool m_mag = false, m_hidden = false, m_visible = false;
};

} // namespace ars1
