package openai

import (
	"context"
	"fmt"
	"net/http"
	"time"

	"github.com/gin-gonic/gin"
	. "github.com/router-for-me/CLIProxyAPI/v6/internal/constant"
	"github.com/router-for-me/CLIProxyAPI/v6/sdk/api/handlers"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

func (h *OpenAIAPIHandler) ImageGenerations(c *gin.Context) {
	rawJSON, err := c.GetRawData()
	if err != nil {
		c.JSON(http.StatusBadRequest, handlers.ErrorResponse{
			Error: handlers.ErrorDetail{
				Message: fmt.Sprintf("Invalid request: %v", err),
				Type:    "invalid_request_error",
			},
		})
		return
	}

	modelName, geminiJSON, err := convertImagesRequestToGemini(rawJSON)
	if err != nil {
		c.JSON(http.StatusBadRequest, handlers.ErrorResponse{
			Error: handlers.ErrorDetail{
				Message: err.Error(),
				Type:    "invalid_request_error",
			},
		})
		return
	}

	c.Header("Content-Type", "application/json")
	cliCtx, cliCancel := h.GetContextWithCancel(h, c, context.Background())
	stopKeepAlive := h.StartNonStreamingKeepAlive(c, cliCtx)
	resp, errMsg := h.ExecuteWithAuthManager(cliCtx, Gemini, modelName, geminiJSON, "")
	stopKeepAlive()
	if errMsg != nil {
		h.WriteErrorResponse(c, errMsg)
		cliCancel(errMsg.Error)
		return
	}

	imagesResp := convertGeminiResponseToImagesResponse(resp)
	if len(imagesResp) == 0 {
		c.JSON(http.StatusBadGateway, handlers.ErrorResponse{
			Error: handlers.ErrorDetail{
				Message: "no image data in response",
				Type:    "server_error",
			},
		})
		cliCancel()
		return
	}

	_, _ = c.Writer.Write(imagesResp)
	cliCancel()
}

func convertImagesRequestToGemini(rawJSON []byte) (modelName string, geminiJSON []byte, err error) {
	modelName = gjson.GetBytes(rawJSON, "model").String()
	if modelName == "" {
		return "", nil, fmt.Errorf("model is required")
	}

	prompt := gjson.GetBytes(rawJSON, "prompt").String()
	if prompt == "" {
		return "", nil, fmt.Errorf("prompt is required")
	}

	if responseFormat := gjson.GetBytes(rawJSON, "response_format"); responseFormat.Exists() && responseFormat.String() != "b64_json" {
		return "", nil, fmt.Errorf("only b64_json response_format is supported")
	}

	geminiJSON = []byte(`{}`)
	geminiJSON, err = sjson.SetBytes(geminiJSON, "contents.0.parts.0.text", prompt)
	if err != nil {
		return "", nil, fmt.Errorf("invalid request: %v", err)
	}

	geminiJSON, err = sjson.SetBytes(geminiJSON, "generationConfig.responseModalities", []string{"IMAGE", "TEXT"})
	if err != nil {
		return "", nil, fmt.Errorf("invalid request: %v", err)
	}

	return modelName, geminiJSON, nil
}

func convertGeminiResponseToImagesResponse(geminiResp []byte) []byte {
	parts := gjson.GetBytes(geminiResp, "candidates.0.content.parts")
	if !parts.Exists() || !parts.IsArray() {
		return nil
	}

	imageData := ""
	parts.ForEach(func(_, part gjson.Result) bool {
		data := part.Get("inlineData.data")
		if data.Exists() && data.String() != "" {
			imageData = data.String()
			return false
		}
		return true
	})

	if imageData == "" {
		return nil
	}

	out := []byte(`{"created":0,"data":[{"b64_json":""}]}`)
	out, err := sjson.SetBytes(out, "created", time.Now().Unix())
	if err != nil {
		return nil
	}

	out, err = sjson.SetBytes(out, "data.0.b64_json", imageData)
	if err != nil {
		return nil
	}

	return out
}
