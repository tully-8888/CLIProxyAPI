package openai

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/router-for-me/CLIProxyAPI/v6/internal/registry"
	"github.com/router-for-me/CLIProxyAPI/v6/sdk/api/handlers"
	coreauth "github.com/router-for-me/CLIProxyAPI/v6/sdk/cliproxy/auth"
	coreexecutor "github.com/router-for-me/CLIProxyAPI/v6/sdk/cliproxy/executor"
	sdkconfig "github.com/router-for-me/CLIProxyAPI/v6/sdk/config"
	"github.com/tidwall/gjson"
)

// imageCaptureExecutor is a fake executor for image generation tests.
// It returns "gemini" from Identifier() because ImageGenerations hardcodes
// "gemini" in the call to ExecuteWithAuthManager.
type imageCaptureExecutor struct {
	responsePayload []byte
	calls           int
}

func (e *imageCaptureExecutor) Identifier() string { return "gemini" }

func (e *imageCaptureExecutor) Execute(_ context.Context, _ *coreauth.Auth, _ coreexecutor.Request, _ coreexecutor.Options) (coreexecutor.Response, error) {
	e.calls++
	return coreexecutor.Response{Payload: e.responsePayload}, nil
}

func (e *imageCaptureExecutor) ExecuteStream(context.Context, *coreauth.Auth, coreexecutor.Request, coreexecutor.Options) (<-chan coreexecutor.StreamChunk, error) {
	return nil, errors.New("not implemented")
}

func (e *imageCaptureExecutor) Refresh(_ context.Context, auth *coreauth.Auth) (*coreauth.Auth, error) {
	return auth, nil
}

func (e *imageCaptureExecutor) CountTokens(context.Context, *coreauth.Auth, coreexecutor.Request, coreexecutor.Options) (coreexecutor.Response, error) {
	return coreexecutor.Response{}, errors.New("not implemented")
}

func (e *imageCaptureExecutor) HttpRequest(context.Context, *coreauth.Auth, *http.Request) (*http.Response, error) {
	return nil, errors.New("not implemented")
}

// setupImageTest wires up auth manager, registry, and router for a single image test.
func setupImageTest(t *testing.T, authID string, modelName string, executor *imageCaptureExecutor) *gin.Engine {
	t.Helper()
	gin.SetMode(gin.TestMode)

	manager := coreauth.NewManager(nil, nil, nil)
	manager.RegisterExecutor(executor)

	auth := &coreauth.Auth{ID: authID, Provider: executor.Identifier(), Status: coreauth.StatusActive}
	if _, err := manager.Register(context.Background(), auth); err != nil {
		t.Fatalf("Register auth: %v", err)
	}
	registry.GetGlobalRegistry().RegisterClient(auth.ID, auth.Provider, []*registry.ModelInfo{{ID: modelName}})
	t.Cleanup(func() {
		registry.GetGlobalRegistry().UnregisterClient(auth.ID)
	})

	base := handlers.NewBaseAPIHandlers(&sdkconfig.SDKConfig{}, manager)
	h := NewOpenAIAPIHandler(base)
	router := gin.New()
	router.POST("/v1/images/generations", h.ImageGenerations)
	return router
}

func TestImageGenerations_MissingModel(t *testing.T) {
	executor := &imageCaptureExecutor{}
	router := setupImageTest(t, "images-test-1", "gemini-3-pro-image-preview", executor)

	req := httptest.NewRequest(http.MethodPost, "/v1/images/generations", strings.NewReader(`{"prompt":"hello"}`))
	req.Header.Set("Content-Type", "application/json")
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)

	if resp.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want %d", resp.Code, http.StatusBadRequest)
	}

	var errResp handlers.ErrorResponse
	if err := json.Unmarshal(resp.Body.Bytes(), &errResp); err != nil {
		t.Fatalf("unmarshal error response: %v", err)
	}
	if errResp.Error.Message != "model is required" {
		t.Fatalf("error message = %q, want %q", errResp.Error.Message, "model is required")
	}
	if executor.calls != 0 {
		t.Fatalf("executor calls = %d, want 0", executor.calls)
	}
}

func TestImageGenerations_MissingPrompt(t *testing.T) {
	executor := &imageCaptureExecutor{}
	router := setupImageTest(t, "images-test-2", "gemini-3-pro-image-preview", executor)

	req := httptest.NewRequest(http.MethodPost, "/v1/images/generations", strings.NewReader(`{"model":"gemini-3-pro-image-preview"}`))
	req.Header.Set("Content-Type", "application/json")
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)

	if resp.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want %d", resp.Code, http.StatusBadRequest)
	}

	var errResp handlers.ErrorResponse
	if err := json.Unmarshal(resp.Body.Bytes(), &errResp); err != nil {
		t.Fatalf("unmarshal error response: %v", err)
	}
	if errResp.Error.Message != "prompt is required" {
		t.Fatalf("error message = %q, want %q", errResp.Error.Message, "prompt is required")
	}
	if executor.calls != 0 {
		t.Fatalf("executor calls = %d, want 0", executor.calls)
	}
}

func TestImageGenerations_UnsupportedResponseFormat(t *testing.T) {
	executor := &imageCaptureExecutor{}
	router := setupImageTest(t, "images-test-3", "gemini-3-pro-image-preview", executor)

	req := httptest.NewRequest(http.MethodPost, "/v1/images/generations",
		strings.NewReader(`{"model":"gemini-3-pro-image-preview","prompt":"hello","response_format":"url"}`))
	req.Header.Set("Content-Type", "application/json")
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)

	if resp.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want %d", resp.Code, http.StatusBadRequest)
	}

	var errResp handlers.ErrorResponse
	if err := json.Unmarshal(resp.Body.Bytes(), &errResp); err != nil {
		t.Fatalf("unmarshal error response: %v", err)
	}
	if errResp.Error.Message != "only b64_json response_format is supported" {
		t.Fatalf("error message = %q, want %q", errResp.Error.Message, "only b64_json response_format is supported")
	}
	if executor.calls != 0 {
		t.Fatalf("executor calls = %d, want 0", executor.calls)
	}
}

func TestImageGenerations_ValidRequest(t *testing.T) {
	executor := &imageCaptureExecutor{
		responsePayload: []byte(`{"candidates":[{"content":{"parts":[{"inlineData":{"data":"/9j/4AAQ"}}]}}]}`),
	}
	router := setupImageTest(t, "images-test-4", "gemini-3-pro-image-preview", executor)

	req := httptest.NewRequest(http.MethodPost, "/v1/images/generations",
		strings.NewReader(`{"model":"gemini-3-pro-image-preview","prompt":"A sunset"}`))
	req.Header.Set("Content-Type", "application/json")
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)

	if resp.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d; body = %s", resp.Code, http.StatusOK, resp.Body.String())
	}

	body := resp.Body.String()
	created := gjson.Get(body, "created").Int()
	if created == 0 {
		t.Fatalf("created = 0, want non-zero timestamp")
	}

	b64 := gjson.Get(body, "data.0.b64_json").String()
	if b64 != "/9j/4AAQ" {
		t.Fatalf("b64_json = %q, want %q", b64, "/9j/4AAQ")
	}

	if executor.calls != 1 {
		t.Fatalf("executor calls = %d, want 1", executor.calls)
	}
}

func TestImageGenerations_NoImageInResponse(t *testing.T) {
	executor := &imageCaptureExecutor{
		responsePayload: []byte(`{"candidates":[{"content":{"parts":[{"text":"no image here"}]}}]}`),
	}
	router := setupImageTest(t, "images-test-5", "gemini-3-pro-image-preview", executor)

	req := httptest.NewRequest(http.MethodPost, "/v1/images/generations",
		strings.NewReader(`{"model":"gemini-3-pro-image-preview","prompt":"A sunset"}`))
	req.Header.Set("Content-Type", "application/json")
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)

	if resp.Code != http.StatusBadGateway {
		t.Fatalf("status = %d, want %d; body = %s", resp.Code, http.StatusBadGateway, resp.Body.String())
	}

	var errResp handlers.ErrorResponse
	if err := json.Unmarshal(resp.Body.Bytes(), &errResp); err != nil {
		t.Fatalf("unmarshal error response: %v", err)
	}
	if errResp.Error.Message != "no image data in response" {
		t.Fatalf("error message = %q, want %q", errResp.Error.Message, "no image data in response")
	}
	if executor.calls != 1 {
		t.Fatalf("executor calls = %d, want 1", executor.calls)
	}
}
